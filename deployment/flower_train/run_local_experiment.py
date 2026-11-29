"""Run Flower FedAvg locally through actual Step 41 ClientApp handlers."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path
from typing import Iterable

import torch
from flwr.app import Context, Message, RecordDict
from flwr.serverapp import Grid
from flwr.supercore.task_identity import TaskIdentity

from deployment.flower_train.client_app import evaluate, train
from deployment.flower_train.client_data import load_client_data
from deployment.flower_train.config import FederatedConfig, load_federated_config
from deployment.flower_train.model_state import (
    create_global_model,
    load_model_state,
    model_state_digest,
)
from deployment.flower_train.server_app import (
    DEFAULT_CONFIG,
    ExperimentArtifacts,
    load_global_checkpoint,
    resolve_assignments,
    run_server,
)


class InProcessGrid(Grid):
    """Small in-process Flower Grid for local real-data integration checks."""

    def __init__(self, client_ids: tuple[str, ...], profile: int) -> None:
        self._client_ids = client_ids
        self._profile = profile
        self._pending_replies: list[Message] = []

    @property
    def run(self):
        return None

    def set_run(self, run) -> None:
        del run

    def get_node_ids(self) -> Iterable[int]:
        return range(1, len(self._client_ids) + 1)

    def create_message(
        self,
        content: RecordDict,
        message_type: str,
        dst_node_id: int,
        group_id: str,
        ttl: float | None = None,
    ) -> Message:
        TaskIdentity.task_id = 1
        TaskIdentity.run_id = 1
        TaskIdentity.node_id = 0
        return Message(
            content=content,
            message_type=message_type,
            dst_node_id=dst_node_id,
            group_id=group_id,
            ttl=ttl,
        )

    def push_messages(self, messages: Iterable[Message]) -> Iterable[str]:
        message_ids: list[str] = []
        for message in messages:
            if not message.metadata.message_id:
                # The in-memory transport supplies IDs just as SuperLink does.
                message.metadata.__dict__["_message_id"] = uuid.uuid4().hex
            message_ids.append(message.metadata.message_id)
            self._pending_replies.append(self._dispatch(message))
        return message_ids

    def pull_messages(self, reply_to_message_ids=None, *, message_ids=None):
        if reply_to_message_ids is not None and message_ids is not None:
            raise ValueError("Provide only one reply correlation argument")
        selected_ids = reply_to_message_ids
        if selected_ids is None:
            selected_ids = message_ids
        if selected_ids is None:
            replies = self._pending_replies
            self._pending_replies = []
            return replies
        selected = set(selected_ids)
        replies = [
            reply
            for reply in self._pending_replies
            if reply.metadata.reply_to_message_id in selected
        ]
        self._pending_replies = [
            reply
            for reply in self._pending_replies
            if reply.metadata.reply_to_message_id not in selected
        ]
        return replies

    def send_and_receive(
        self,
        messages: Iterable[Message],
        *,
        timeout: float | None = None,
    ) -> Iterable[Message]:
        del timeout
        return [self._dispatch(message) for message in messages]

    def _dispatch(self, message: Message) -> Message:
        node_id = message.metadata.dst_node_id
        if node_id < 1 or node_id > len(self._client_ids):
            raise ValueError(f"Unknown in-process Flower node ID: {node_id}")
        client_id = self._client_ids[node_id - 1]
        TaskIdentity.task_id = 1
        TaskIdentity.run_id = 1
        TaskIdentity.node_id = node_id
        context = Context(
            run_id=1,
            node_id=node_id,
            node_config={"physical-pi-id": client_id},
            state=RecordDict(),
            run_config={"mapping-profile": self._profile},
        )
        if message.metadata.message_type == "train":
            return train(message, context)
        if message.metadata.message_type == "evaluate":
            return evaluate(message, context)
        raise ValueError(
            f"Unsupported Flower message type: {message.metadata.message_type}"
        )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--experiment-id")
    return parser.parse_args()


def main() -> None:
    args = _arguments()
    config = load_federated_config(args.config)
    updates = config.as_dict()
    if args.rounds is not None:
        updates["num_rounds"] = args.rounds
    if args.experiment_id:
        updates["experiment_id"] = args.experiment_id
    config = FederatedConfig.from_mapping(updates)
    artifacts = ExperimentArtifacts(config)
    grid = InProcessGrid(config.selected_clients, config.mapping_profile)

    TaskIdentity.task_id = 1
    TaskIdentity.run_id = 1
    TaskIdentity.node_id = 0
    started = time.perf_counter()
    result = run_server(grid, config, artifacts=artifacts)
    latest = artifacts.directory / "checkpoints" / "global_latest.pt"
    restored, checkpoint = load_global_checkpoint(latest)
    final_model = create_global_model(
        num_features=restored.num_features,
        seed=config.random_seed,
    )
    load_model_state(final_model, result.arrays.to_torch_state_dict())
    _, _, building = load_client_data(
        config.selected_clients[0],
        profile=config.mapping_profile,
    )
    inputs = torch.as_tensor(
        building.splits["validation"].X[:2],
        dtype=torch.float32,
    )
    restored.eval()
    final_model.eval()
    with torch.inference_mode():
        restored_predictions = restored(inputs)
        final_predictions = final_model(inputs)
    if not torch.isfinite(restored_predictions).all():
        raise RuntimeError("Restored global checkpoint produced non-finite predictions")
    if not torch.equal(restored_predictions, final_predictions):
        raise RuntimeError("Restored global checkpoint predictions differ from final model")

    metadata = json.loads(
        (artifacts.directory / "experiment_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    round_events = [
        json.loads(line)
        for line in (artifacts.directory / "round_metrics.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    final_digest = model_state_digest(result.arrays.to_torch_state_dict())
    if final_digest == metadata["initial_model_sha256"]:
        raise RuntimeError("FedAvg did not change the initial global model")
    if len({event["global_model_sha256"] for event in round_events}) != len(
        round_events
    ):
        raise RuntimeError("Global CNN parameters did not change across rounds")

    summary = {
        "status": "passed",
        "experiment_id": artifacts.config.experiment_id,
        "rounds_requested": config.num_rounds,
        "rounds_completed": len(result.train_metrics_clientapp),
        "clients": list(config.selected_clients),
        "output_directory": str(artifacts.directory),
        "elapsed_seconds": time.perf_counter() - started,
        "execution_mode": "in-process Flower FedAvg with actual Step 41 handlers",
        "physical_pis_used": False,
        "distinct_buildings": len(
            {
                item["building_id"]
                for item in resolve_assignments(config).values()
            }
        ),
        "checkpoint_restoration": "passed",
        "restored_predictions_finite": True,
        "restored_predictions_match_final_model": True,
        "initial_and_final_model_differ": True,
        "round_model_hashes": [
            event["global_model_sha256"] for event in round_events
        ],
        "checkpoint_round": checkpoint["communication_round"],
    }
    print(summary)


if __name__ == "__main__":
    main()
