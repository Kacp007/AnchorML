import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import Config
from core.networks import (
    PROFILES,
    get_profile,
    is_well_known_dev_key,
    profile_for_chain_id,
)

ANVIL_0 = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"


class ProfileTests(unittest.TestCase):
    def test_known_profiles(self):
        self.assertEqual(get_profile("sepolia").chain_id, 11155111)
        self.assertEqual(get_profile("baseSepolia").chain_id, 84532)
        self.assertEqual(get_profile(None).key, "localhost")

    def test_alternative_spellings(self):
        self.assertEqual(get_profile("base-sepolia").key, "baseSepolia")
        self.assertEqual(get_profile("BASE_SEPOLIA").key, "baseSepolia")

    def test_unknown_network_raises(self):
        with self.assertRaises(ValueError):
            get_profile("mainnet")

    def test_profile_for_chain_id(self):
        self.assertEqual(profile_for_chain_id(84532).key, "baseSepolia")
        self.assertIsNone(profile_for_chain_id(1))

    def test_layers(self):
        self.assertEqual(PROFILES["sepolia"].layer, "L1")
        self.assertEqual(PROFILES["baseSepolia"].layer, "L2")
        self.assertEqual(PROFILES["baseSepolia"].settlement, "sepolia")

    def test_public_rpc_urls_carry_no_path_secrets(self):
        for profile in PROFILES.values():
            self.assertNotIn("?", profile.public_rpc_url)

    def test_explorer_urls(self):
        self.assertEqual(
            PROFILES["sepolia"].explorer_tx_url("abc"),
            "https://sepolia.etherscan.io/tx/0xabc",
        )
        self.assertIsNone(PROFILES["localhost"].explorer_tx_url("0xabc"))


class DevKeyGuardTests(unittest.TestCase):
    def test_detects_dev_keys(self):
        self.assertTrue(is_well_known_dev_key(ANVIL_0))
        self.assertTrue(is_well_known_dev_key(ANVIL_0[2:].upper()))
        self.assertFalse(is_well_known_dev_key("0x" + "11" * 32))
        self.assertFalse(is_well_known_dev_key(""))

    def test_public_network_refuses_dev_and_missing_keys(self):
        with patch.object(Config, "IS_PUBLIC_NETWORK", True), \
                patch.object(Config, "NETWORK", "sepolia"):
            with self.assertRaises(ValueError):
                Config.validate_signing_key(ANVIL_0)
            with self.assertRaises(ValueError):
                Config.validate_signing_key("")
            Config.validate_signing_key("0x" + "11" * 32)

    def test_local_network_allows_dev_key(self):
        with patch.object(Config, "IS_PUBLIC_NETWORK", False):
            Config.validate_signing_key(ANVIL_0)


if __name__ == "__main__":
    unittest.main()
