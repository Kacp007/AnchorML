"""
Network profiles: the chains the backend, deploy script and benchmarks know.

Profiles are read from ``networks.json`` at the repository root, the single
network definition that ``hardhat.config.js`` and ``start.ps1`` read too.
Adding a network is one edit there.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Dict, Mapping, Optional

DEFAULT_NETWORK = "localhost"
NETWORKS_FILE = Path(__file__).resolve().parents[2] / "networks.json"


class FinalityMode(str, Enum):
    """How a network reports finality.

    ``TAG``: poll the node's ``safe`` / ``finalized`` block tags.
    ``INSTANT``: a dev node with no consensus. Anvil derives the tags from a
    fixed depth, so they never advance under automine; finality equals
    inclusion there.
    """

    TAG = "tag"
    INSTANT = "instant"


@dataclass(frozen=True)
class NetworkProfile:
    key: str
    display_name: str
    chain_id: int
    layer: str  # "L1" or "L2"
    stack: str  # consensus / rollup stack, for the benchmark description
    is_public: bool
    rpc_env: str  # setting holding this network's (possibly keyed) RPC URL
    default_rpc_url: str
    # RPC URL safe to hand to MetaMask. Never the keyed provider URL.
    public_rpc_url: str
    explorer_url: str = ""
    settlement: str = ""  # L1 a rollup settles to
    finality_semantics: str = ""
    finality_mode: FinalityMode = FinalityMode.TAG
    receipt_poll_s: float = 0.25
    finality_poll_s: float = 4.0
    # Dev node whose measurement runs revert to an ``evm_snapshot`` before
    # every cell visit, so each series starts from the same chain state. Only
    # the measurement node: on the app's own node a revert would also erase
    # what the app wrote during the run. Never on a public network.
    evm_snapshots: bool = False

    def as_dict(self) -> Dict:
        data = asdict(self)
        data["finality_mode"] = self.finality_mode.value
        return data

    @property
    def deploy_command(self) -> str:
        return f"npx hardhat run scripts/deploy.js --network {self.key}"

    def explorer_tx_url(self, tx_hash: str) -> Optional[str]:
        if not self.explorer_url or not tx_hash:
            return None
        h = tx_hash if str(tx_hash).startswith("0x") else f"0x{tx_hash}"
        return f"{self.explorer_url.rstrip('/')}/tx/{h}"

    def explorer_address_url(self, address: str) -> Optional[str]:
        if not self.explorer_url or not address:
            return None
        return f"{self.explorer_url.rstrip('/')}/address/{address}"


_PROFILE_FIELDS = {
    "display_name", "chain_id", "layer", "stack", "is_public", "rpc_env",
    "default_rpc_url", "public_rpc_url", "explorer_url", "settlement",
    "finality_semantics", "finality_mode", "receipt_poll_s", "finality_poll_s",
    "evm_snapshots",
}


def load_profiles(path: Path = NETWORKS_FILE) -> Dict[str, NetworkProfile]:
    """Read the shared network definition file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    profiles = {}
    for key, raw in data["networks"].items():
        fields = {k: v for k, v in raw.items() if k in _PROFILE_FIELDS}
        fields["finality_mode"] = FinalityMode(fields.get("finality_mode", "tag"))
        if fields.get("is_public") and fields.get("evm_snapshots"):
            raise ValueError(f"{key}: evm_snapshots is for local dev nodes, never a public network")
        profiles[key] = NetworkProfile(key=key, **fields)
    return profiles


PROFILES: Dict[str, NetworkProfile] = load_profiles()

# The first 20 accounts of the public Hardhat/Anvil test mnemonic
# ("test test ... junk", m/44'/60'/0'/0/i). Their keys are published, so
# anything sent to them on a public chain is swept by bots within seconds.
# Kept as addresses so no key material is listed here.
WELL_KNOWN_DEV_ADDRESSES = frozenset(
    a.lower()
    for a in (
        "0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266",
        "0x70997970C51812dc3A010C7d01b50e0d17dc79C8",
        "0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC",
        "0x90F79bf6EB2c4f870365E785982E1f101E93b906",
        "0x15d34AAf54267DB7D7c367839AAf71A00a2C6A65",
        "0x9965507D1a55bcC2695C58ba16FB37d819B0A4dc",
        "0x976EA74026E726554dB657fA54763abd0C3a0aa9",
        "0x14dC79964da2C08b23698B3D3cc7Ca32193d9955",
        "0x23618e81E3f5cdF7f54C3d65f7FBc0aBf5B21E8f",
        "0xa0Ee7A142d267C1f36714E4a8F75612F20a79720",
        "0xBcd4042DE499D14e55001CcbB24a551F3b954096",
        "0x71bE63f3384f5fb98995898A86B02Fb2426c5788",
        "0xFABB0ac9d68B0B445fB7357272Ff202C5651694a",
        "0x1CBd3b2770909D4e10f157cABC84C7264073C9Ec",
        "0xdF3e18d64BC6A983f673Ab319CCaE4f1a57C7097",
        "0xcd3B766CCDd6AE721141F452C550Ca635964ce71",
        "0x2546BcD3c84621e976D8185a91A922aE77ECEc30",
        "0xbDA5747bFD65F08deb54cb465eB87D40e51B197E",
        "0xdD2FD4581271e230360230F9337D5c0430Bf44C0",
        "0x8626f6940E2eb28930eFb4CeF49B2d1F2C9C1199",
    )
)


def get_profile(
    key: Optional[str], profiles: Mapping[str, NetworkProfile] = PROFILES
) -> NetworkProfile:
    name = (key or DEFAULT_NETWORK).strip()
    if name in profiles:
        return profiles[name]
    # Accept a few spellings (base-sepolia, BASE_SEPOLIA).
    norm = name.replace("-", "").replace("_", "").lower()
    for k, profile in profiles.items():
        if k.lower() == norm:
            return profile
    raise ValueError(
        f"Unknown network {name!r}. Known networks: {', '.join(profiles)}"
    )


def is_well_known_dev_address(address: Optional[str]) -> bool:
    return bool(address) and str(address).lower() in WELL_KNOWN_DEV_ADDRESSES

