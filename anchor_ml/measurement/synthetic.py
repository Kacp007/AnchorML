"""Synthetic inputs of the scenarios: random record hashes and the setup model
the records refer to.
"""

from __future__ import annotations

import secrets
from typing import Any, Callable, Dict, List, Optional

from anchor_ml.measurement.preflight import PlannedCall


def random_hash() -> str:
    """A random non-zero bytes32 as ``0x`` hex (synthetic payloads)."""
    while True:
        h = secrets.token_hex(32)
        if int(h, 16) != 0:
            return "0x" + h


class SetupModel:
    """The synthetic model a scenario's records refer to.

    Registered once per run in the scenario's setup (not measured), unless the
    operator names an existing model (``--model-id``). Within a scenario its
    fields have a fixed size, so the cost estimate's sample registration costs
    what the real one will.
    """

    def __init__(self, bc, scenario: str, run_id: str, model_id: Optional[int] = None):
        self.bc = bc
        self.scenario = scenario
        self.run_id = run_id
        self.model_id = model_id

    def _fields(self) -> Dict[str, Any]:
        return dict(
            model_name=f"{self.scenario}-{self.run_id}",
            model_version="setup",
            model_hash=random_hash(),
            training_params=(f'{{"benchmark":"{self.scenario}",'
                             f'"framework":"none","task":"anchoring"}}'),
            accuracy=9000,
            model_type="benchmark",
            description=f"{self.scenario} scenario model (synthetic, fixed size).",
        )

    def planned_calls(self) -> List[PlannedCall]:
        if self.model_id is not None:
            return []
        return [PlannedCall("registerModel", self.bc.register_model_call(**self._fields()), 1)]

    def register(self, log: Callable[[str], None]) -> int:
        """The model id, registering the model first when there is none."""
        if self.model_id is None:
            log("Registering the model the records will reference...")
            result = self.bc.register_model(**self._fields())
            self.model_id = int(result["model_id"])
            log(f"  model id {self.model_id} (tx {result['tx_hash']})")
        return self.model_id
