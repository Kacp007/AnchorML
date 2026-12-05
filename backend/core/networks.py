"""
Network profiles: the chains the backend, deploy script and benchmarks know.

Profile keys match the Hardhat network names in ``hardhat.config.js`` so one
value (``AI_AUDIT_NETWORK``) selects the same chain on both sides.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

DEFAULT_NETWORK = "localhost"


@dataclass(frozen=True)
class NetworkProfile:
    key: str
    display_name: str
    chain_id: int
    layer: str  # "L1" or "L2"
    stack: str  # consensus / rollup stack, for the benchmark description
    is_public: bool
    rpc_env: str  # env var holding this network's (possibly keyed) RPC URL
    default_rpc_url: str
    # RPC URL safe to hand to MetaMask. Never the keyed provider URL.
    public_rpc_url: str
    explorer_url: str = ""
    settlement: str = ""  # L1 a rollup settles to
    finality_semantics: str = ""
    # "tag": poll the node's safe/finalized block tags. "instant": a dev node
    # with no consensus (Anvil derives the tags from a fixed depth, so they
    # never advance under automine); finality equals inclusion there.
    finality_mode: str = "tag"
    receipt_poll_s: float = 0.25
    finality_poll_s: float = 4.0
    # How far back (in seconds) to look for a wallet tx after an iframe replay.
    recovery_lookback_s: int = 600
    nominal_block_time_s: float = 12.0

    def as_dict(self) -> Dict:
        return asdict(self)

    def explorer_tx_url(self, tx_hash: str) -> Optional[str]:
        if not self.explorer_url or not tx_hash:
            return None
        h = tx_hash if str(tx_hash).startswith("0x") else f"0x{tx_hash}"
        return f"{self.explorer_url.rstrip('/')}/tx/{h}"

    def explorer_address_url(self, address: str) -> Optional[str]:
        if not self.explorer_url or not address:
            return None
        return f"{self.explorer_url.rstrip('/')}/address/{address}"


PROFILES: Dict[str, NetworkProfile] = {
    "localhost": NetworkProfile(
        key="localhost",
        display_name="AI Audit Anvil",
        chain_id=1337,
        layer="L1",
        stack="anvil (local dev node, automine)",
        is_public=False,
        rpc_env="RPC_URL",
        default_rpc_url="http://127.0.0.1:8545",
        public_rpc_url="http://127.0.0.1:8545",
        finality_semantics="dev node, no consensus: final on inclusion",
        finality_mode="instant",
        receipt_poll_s=0.05,
        finality_poll_s=0.5,
        recovery_lookback_s=600,
        nominal_block_time_s=1.0,
    ),
    "sepolia": NetworkProfile(
        key="sepolia",
        display_name="Sepolia",
        chain_id=11155111,
        layer="L1",
        stack="ethereum-pos (Casper FFG + LMD-GHOST)",
        is_public=True,
        rpc_env="SEPOLIA_RPC_URL",
        default_rpc_url="https://ethereum-sepolia-rpc.publicnode.com",
        public_rpc_url="https://ethereum-sepolia-rpc.publicnode.com",
        explorer_url="https://sepolia.etherscan.io",
        finality_semantics="L1 PoS: finalized checkpoint (~2 epochs)",
        receipt_poll_s=0.25,
        finality_poll_s=4.0,
        recovery_lookback_s=600,
        nominal_block_time_s=12.0,
    ),
    "baseSepolia": NetworkProfile(
        key="baseSepolia",
        display_name="Base Sepolia",
        chain_id=84532,
        layer="L2",
        stack="op-stack (optimistic rollup, single sequencer)",
        is_public=True,
        rpc_env="BASE_SEPOLIA_RPC_URL",
        default_rpc_url="https://sepolia.base.org",
        public_rpc_url="https://sepolia.base.org",
        explorer_url="https://sepolia.basescan.org",
        settlement="sepolia",
        finality_semantics="L2: block derived from an L1 batch that is finalized on Sepolia",
        receipt_poll_s=0.05,
        finality_poll_s=4.0,
        recovery_lookback_s=600,
        nominal_block_time_s=2.0,
    ),
}

# Well-known dev keys (Hardhat/Anvil accounts #0-#2). Anything sent to them on
# a public chain is swept by bots within seconds.
WELL_KNOWN_DEV_KEYS = frozenset(
    k.lower()
    for k in (
        "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80",
        "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d",
        "0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a",
    )
)


def get_profile(key: Optional[str]) -> NetworkProfile:
    name = (key or DEFAULT_NETWORK).strip()
    if name in PROFILES:
        return PROFILES[name]
    # Accept a few spellings (base-sepolia, BASE_SEPOLIA).
    norm = name.replace("-", "").replace("_", "").lower()
    for k, profile in PROFILES.items():
        if k.lower() == norm:
            return profile
    raise ValueError(
        f"Unknown network {name!r}. Known networks: {', '.join(PROFILES)}"
    )


def profile_for_chain_id(chain_id: int) -> Optional[NetworkProfile]:
    for profile in PROFILES.values():
        if profile.chain_id == int(chain_id):
            return profile
    return None


def is_well_known_dev_key(private_key: Optional[str]) -> bool:
    if not private_key:
        return False
    key = private_key.strip().lower()
    if not key.startswith("0x"):
        key = "0x" + key
    return key in WELL_KNOWN_DEV_KEYS
