import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.networks import (
    NETWORKS_FILE,
    PROFILES,
    FinalityMode,
    get_profile,
    is_well_known_dev_address,
    load_profiles,
)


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

    def test_layers(self):
        self.assertEqual(PROFILES["sepolia"].layer, "L1")
        self.assertEqual(PROFILES["baseSepolia"].layer, "L2")
        self.assertEqual(PROFILES["baseSepolia"].settlement, "sepolia")

    def test_finality_mode_is_an_enum(self):
        self.assertIs(PROFILES["localhost"].finality_mode, FinalityMode.INSTANT)
        self.assertIs(PROFILES["sepolia"].finality_mode, FinalityMode.TAG)

    def test_public_rpc_urls_carry_no_path_secrets(self):
        for profile in PROFILES.values():
            self.assertNotIn("?", profile.public_rpc_url)

    def test_explorer_urls(self):
        self.assertEqual(
            PROFILES["sepolia"].explorer_tx_url("abc"),
            "https://sepolia.etherscan.io/tx/0xabc",
        )
        self.assertIsNone(PROFILES["localhost"].explorer_tx_url("0xabc"))

    def test_deploy_command_names_the_network(self):
        self.assertEqual(
            PROFILES["baseSepolia"].deploy_command,
            "npx hardhat run scripts/deploy.js --network baseSepolia",
        )


class SharedDefinitionTests(unittest.TestCase):
    def test_profiles_come_from_the_shared_file(self):
        data = json.loads(NETWORKS_FILE.read_text(encoding="utf-8"))
        self.assertEqual(set(data["networks"]), set(PROFILES))

    def test_adding_a_network_is_one_entry(self):
        data = json.loads(NETWORKS_FILE.read_text(encoding="utf-8"))
        data["networks"]["holesky"] = {**data["networks"]["sepolia"], "chain_id": 17000,
                                       "display_name": "Holesky"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "networks.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            profiles = load_profiles(path)
        self.assertEqual(get_profile("holesky", profiles).chain_id, 17000)


class DevAddressTests(unittest.TestCase):
    def test_first_twenty_mnemonic_accounts_are_known(self):
        self.assertTrue(is_well_known_dev_address("0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266"))
        self.assertTrue(is_well_known_dev_address("0x8626f6940e2eb28930efb4cef49b2d1f2c9c1199"))
        self.assertFalse(is_well_known_dev_address("0x" + "11" * 20))
        self.assertFalse(is_well_known_dev_address(""))


if __name__ == "__main__":
    unittest.main()
