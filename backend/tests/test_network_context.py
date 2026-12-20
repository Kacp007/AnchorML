import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.context import (
    DeploymentMismatchError,
    MissingDeploymentError,
    resolve_context,
)

ANVIL_0 = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"
# Account #19 of the public test mnemonic: a dev key the old 3-key list missed.
ANVIL_19 = "0xdf57089febbacf7ba0bc227dafbffa9fc08a93fdc68e1e42411a14efcf23656e"
FRESH_KEY = "0x" + "11" * 32
ADDR = {
    "AccessRegistry": "0x" + "a1" * 20,
    "AIModelRegistry": "0x" + "a2" * 20,
    "ModelAudit": "0x" + "a3" * 20,
    "InferenceStore": "0x" + "a4" * 20,
}


class _Root:
    """A throwaway project root with an optional .env and deployment files."""

    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name)

    def close(self):
        self._tmp.cleanup()

    def env_file(self, **values):
        lines = [f"{k}={v}" for k, v in values.items()]
        (self.path / ".env").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def deployment(self, network, chain_id, **extra):
        directory = self.path / "deployments"
        directory.mkdir(exist_ok=True)
        payload = {**ADDR, "network": network, "chainId": chain_id,
                   "deployBlock": 42, "deployer": "0x" + "d0" * 20, **extra}
        (directory / f"{network}.json").write_text(json.dumps(payload), encoding="utf-8")

    def legacy_deployment(self, **extra):
        payload = {**ADDR, **extra}
        (self.path / "deployed_addresses.json").write_text(json.dumps(payload), encoding="utf-8")


class ContextTestCase(unittest.TestCase):
    def setUp(self):
        self.root = _Root()
        self.addCleanup(self.root.close)

    def ctx(self, network=None, environ=None):
        return resolve_context(network, environ=environ or {}, root=self.root.path)


class PrecedenceTests(ContextTestCase):
    def test_default_is_localhost(self):
        self.assertEqual(self.ctx().network, "localhost")

    def test_dotenv_beats_default(self):
        self.root.env_file(AI_AUDIT_NETWORK="baseSepolia")
        self.assertEqual(self.ctx().network, "baseSepolia")

    def test_process_environment_beats_dotenv(self):
        self.root.env_file(AI_AUDIT_NETWORK="baseSepolia")
        ctx = self.ctx(environ={"AI_AUDIT_NETWORK": "baseSepolia"})
        self.assertEqual(ctx.network, "baseSepolia")

    def test_explicit_argument_beats_environment(self):
        self.root.env_file(AI_AUDIT_NETWORK="baseSepolia")
        ctx = self.ctx("localhost", environ={"AI_AUDIT_NETWORK": "baseSepolia"})
        self.assertEqual(ctx.network, "localhost")

    def test_settings_follow_the_same_precedence(self):
        self.root.env_file(BASE_SEPOLIA_RPC_URL="https://dotenv.example/v2/a")
        ctx = self.ctx("baseSepolia", environ={"BASE_SEPOLIA_RPC_URL": "https://env.example/v2/b"})
        self.assertEqual(ctx.rpc_url, "https://env.example/v2/b")

    def test_unknown_network_is_refused(self):
        with self.assertRaises(ValueError) as caught:
            self.ctx("mainnet")
        self.assertIn("Known networks", str(caught.exception))

    def test_public_network_never_reuses_the_local_rpc_url(self):
        ctx = self.ctx("baseSepolia", environ={"RPC_URL": "http://127.0.0.1:8545"})
        self.assertEqual(ctx.rpc_url, ctx.profile.default_rpc_url)
        self.assertEqual(ctx.public_rpc_url, ctx.profile.public_rpc_url)


class SigningKeyTests(ContextTestCase):
    def test_local_network_defaults_to_dev_account_zero(self):
        ctx = self.ctx("localhost")
        ctx.check_signing_key(ctx.signing_key.reveal())  # allowed locally
        self.assertEqual(ctx.signing_key.reveal(), ANVIL_0)

    def test_public_network_needs_its_own_key(self):
        ctx = self.ctx("baseSepolia", environ={"PRIVATE_KEY": FRESH_KEY})
        self.assertFalse(ctx.signing_key)
        with self.assertRaises(ValueError):
            ctx.check_signing_key(ctx.signing_key.reveal())

    def test_public_network_refuses_every_mnemonic_dev_account(self):
        for key in (ANVIL_0, ANVIL_19):
            ctx = self.ctx("baseSepolia", environ={"TESTNET_PRIVATE_KEY": key})
            with self.assertRaises(ValueError, msg=key):
                ctx.check_signing_key(ctx.signing_key.reveal())

    def test_public_network_accepts_a_fresh_key(self):
        ctx = self.ctx("baseSepolia", environ={"TESTNET_PRIVATE_KEY": FRESH_KEY})
        ctx.check_signing_key(ctx.signing_key.reveal())

    def test_key_never_appears_in_text_form(self):
        ctx = self.ctx("baseSepolia", environ={"TESTNET_PRIVATE_KEY": FRESH_KEY})
        self.assertNotIn(FRESH_KEY[2:], repr(ctx))
        self.assertNotIn(FRESH_KEY[2:], str(ctx.signing_key))


class DeploymentTests(ContextTestCase):
    def test_loads_the_network_deployment(self):
        self.root.deployment("baseSepolia", 84532)
        dep = self.ctx("baseSepolia").require_deployment()
        self.assertEqual(dep.registry, ADDR["AIModelRegistry"])
        self.assertEqual(dep.chain_id, 84532)
        self.assertEqual(dep.deploy_block, 42)
        self.assertTrue(dep.source.endswith("baseSepolia.json"))

    def test_chain_id_mismatch_is_refused(self):
        self.root.deployment("baseSepolia", 1337)
        ctx = self.ctx("baseSepolia")
        with self.assertRaises(DeploymentMismatchError):
            ctx.require_deployment()

    def test_missing_public_deployment_names_the_deploy_command(self):
        with self.assertRaises(MissingDeploymentError) as caught:
            self.ctx("baseSepolia").require_deployment()
        message = str(caught.exception)
        self.assertIn("baseSepolia", message)
        self.assertIn("scripts/deploy.js --network baseSepolia", message)

    def test_public_network_ignores_local_address_keys_and_legacy_file(self):
        self.root.legacy_deployment(chainId=84532)
        env = {k: ADDR[v] for k, v in (("ACCESS_ADDRESS", "AccessRegistry"),
                                         ("REGISTRY_ADDRESS", "AIModelRegistry"),
                                         ("AUDIT_ADDRESS", "ModelAudit"),
                                         ("INFERENCE_ADDRESS", "InferenceStore"))}
        with self.assertRaises(MissingDeploymentError):
            self.ctx("baseSepolia", environ=env).require_deployment()

    def test_localhost_falls_back_to_the_legacy_file(self):
        self.root.legacy_deployment()  # older files carry no chainId
        dep = self.ctx("localhost").require_deployment()
        self.assertEqual(dep.access, ADDR["AccessRegistry"])
        self.assertEqual(dep.chain_id, 1337)
        self.assertTrue(dep.source.endswith("deployed_addresses.json"))

    def test_localhost_falls_back_to_env_keys(self):
        env = {"ACCESS_ADDRESS": ADDR["AccessRegistry"],
               "REGISTRY_ADDRESS": ADDR["AIModelRegistry"],
               "AUDIT_ADDRESS": ADDR["ModelAudit"],
               "INFERENCE_ADDRESS": ADDR["InferenceStore"]}
        dep = self.ctx("localhost", environ=env).require_deployment()
        self.assertEqual(dep.inference, ADDR["InferenceStore"])
        self.assertEqual(dep.source, "environment")

    def test_network_file_wins_over_legacy(self):
        self.root.legacy_deployment(AccessRegistry="0x" + "ee" * 20)
        self.root.deployment("localhost", 1337)
        dep = self.ctx("localhost").require_deployment()
        self.assertEqual(dep.access, ADDR["AccessRegistry"])

    def test_resolving_never_raises_for_a_bad_deployment(self):
        self.root.deployment("baseSepolia", 1)
        ctx = self.ctx("baseSepolia")  # the error surfaces on use, not on resolve
        self.assertIsNone(ctx.deployment)


class StatePathTests(ContextTestCase):
    def test_state_is_namespaced_by_network(self):
        local = self.ctx("localhost").state
        public = self.ctx("baseSepolia").state
        for kind in ("models", "manifests", "training_params", "benchmark_results", "batches"):
            a, b = getattr(local, kind).primary, getattr(public, kind).primary
            self.assertNotEqual(a, b, kind)
            self.assertEqual(a.name, "localhost")
            self.assertEqual(b.name, "baseSepolia")

    def test_relative_base_dirs_resolve_against_the_root(self):
        ctx = self.ctx("baseSepolia", environ={"MODELS_DIR": "./my-models"})
        self.assertEqual(ctx.state.models.primary, self.root.path / "my-models" / "baseSepolia")

    def test_localhost_reads_fall_back_to_legacy_flat_state(self):
        state = self.ctx("localhost").state.manifests
        state.base.mkdir(parents=True)
        (state.base / "model_old_v1.json").write_text("{}", encoding="utf-8")
        self.assertEqual(state.find("model_old_v1.json"), state.base / "model_old_v1.json")
        # New writes still go to the namespaced directory.
        self.assertEqual(state.path("model_new_v1.json").parent, state.primary)

    def test_namespaced_file_wins_over_legacy(self):
        state = self.ctx("localhost").state.training_params
        state.primary.mkdir(parents=True)
        (state.base / "p.json").write_text("old", encoding="utf-8")
        (state.primary / "p.json").write_text("new", encoding="utf-8")
        self.assertEqual(state.find("p.json").read_text(encoding="utf-8"), "new")

    def test_public_networks_never_read_legacy_state(self):
        state = self.ctx("baseSepolia").state.manifests
        state.base.mkdir(parents=True)
        (state.base / "model_old_v1.json").write_text("{}", encoding="utf-8")
        self.assertIsNone(state.find("model_old_v1.json"))
        self.assertEqual(state.glob("model_*.json"), [])

    def test_batch_files_have_no_legacy_folder_even_on_localhost(self):
        ctx = self.ctx("localhost", environ={"BATCHES_DIR": "./my-batches"})
        state = ctx.state.batches
        self.assertEqual(state.primary, self.root.path / "my-batches" / "localhost")
        state.base.mkdir(parents=True)
        (state.base / "batch_1.json").write_text("{}", encoding="utf-8")
        self.assertIsNone(state.find("batch_1.json"))

    def test_glob_lists_namespaced_then_legacy_without_duplicates(self):
        state = self.ctx("localhost").state.training_params
        state.primary.mkdir(parents=True)
        for directory, name in ((state.primary, "params_a.json"), (state.base, "params_a.json"),
                                (state.base, "params_b.json")):
            (directory / name).write_text("{}", encoding="utf-8")
        found = state.glob("params_*.json")
        self.assertEqual([p.name for p in found], ["params_a.json", "params_b.json"])
        self.assertEqual(found[0].parent, state.primary)


class BenchNetworkTests(ContextTestCase):
    """The measurement node: local, but never sees localhost's legacy state."""

    LOCAL_ENV = {"ACCESS_ADDRESS": ADDR["AccessRegistry"],
                 "REGISTRY_ADDRESS": ADDR["AIModelRegistry"],
                 "AUDIT_ADDRESS": ADDR["ModelAudit"],
                 "INFERENCE_ADDRESS": ADDR["InferenceStore"]}

    def test_bench_has_its_own_chain_rpc_and_deployment(self):
        self.root.deployment("bench", 31337)
        ctx = self.ctx("bench")
        self.assertEqual(ctx.profile.chain_id, 31337)
        self.assertFalse(ctx.profile.is_public)
        self.assertEqual(ctx.rpc_url, "http://127.0.0.1:8546")
        self.assertTrue(ctx.require_deployment().source.endswith("bench.json"))

    def test_bench_rpc_url_comes_from_its_own_setting(self):
        ctx = self.ctx("bench", environ={"BENCH_RPC_URL": "http://10.0.0.5:9999",
                                         "RPC_URL": "http://127.0.0.1:8545"})
        self.assertEqual(ctx.rpc_url, "http://10.0.0.5:9999")

    def test_bench_signs_with_the_local_operator_key(self):
        self.assertEqual(self.ctx("bench").signing_key.reveal(), ANVIL_0)

    def test_bench_ignores_the_legacy_file_and_local_address_keys(self):
        self.root.legacy_deployment()
        with self.assertRaises(MissingDeploymentError) as caught:
            self.ctx("bench", environ=self.LOCAL_ENV).require_deployment()
        self.assertIn("--network bench", str(caught.exception))

    def test_bench_never_reads_legacy_flat_state(self):
        ctx = self.ctx("bench")
        state = ctx.state.models
        state.base.mkdir(parents=True)
        (state.base / "old.joblib").write_text("x", encoding="utf-8")
        self.assertIsNone(state.find("old.joblib"))
        self.assertEqual(state.primary.name, "bench")
        self.assertIsNone(ctx.results.legacy_directory)

    def test_localhost_keeps_its_legacy_fallbacks(self):
        self.root.legacy_deployment()
        self.assertTrue(self.ctx("localhost").require_deployment().source
                        .endswith("deployed_addresses.json"))
        self.assertIsNotNone(self.ctx("localhost").results.legacy_directory)


class ResultsNamingTests(ContextTestCase):
    def _all_names(self, ctx, run_id):
        r = ctx.results
        return [
            r.tx_matrix_raw(run_id), r.tx_matrix_summary(run_id),
            r.tx_matrix_cumulative(), r.training_matrix_run(run_id),
            r.training_matrix_cumulative(), r.training_matrix_progress(),
            r.general_benchmark(),
        ]

    def test_every_name_carries_the_network(self):
        names = self._all_names(self.ctx("baseSepolia"), "20260101T000000Z")
        for path in names:
            self.assertTrue(path.name.startswith("baseSepolia_"), path.name)
            self.assertNotIn("testnet", path.name)
        self.assertEqual(names[0].name, "baseSepolia_tx_matrix_20260101T000000Z_raw.csv")
        self.assertEqual(names[1].name, "baseSepolia_tx_matrix_20260101T000000Z_summary.csv")
        self.assertEqual(names[2].name, "baseSepolia_tx_matrix.csv")
        self.assertEqual(names[3].name, "baseSepolia_training_matrix_20260101T000000Z.csv")
        self.assertEqual(names[4].name, "baseSepolia_training_matrix.csv")

    def test_anvil_and_base_sepolia_results_are_disjoint(self):
        local = set(self._all_names(self.ctx("localhost"), "r1"))
        public = set(self._all_names(self.ctx("baseSepolia"), "r1"))
        self.assertFalse(local & public)
        for path in local:
            self.assertEqual(path.parent, self.ctx("localhost").state.benchmark_results.primary)

    def test_results_can_be_rebased_to_another_directory(self):
        other = self.root.path / "elsewhere"
        rebased = self.ctx("baseSepolia").results.in_dir(other)
        self.assertEqual(rebased.tx_matrix_cumulative(), other / "baseSepolia_tx_matrix.csv")


class RedactionTests(ContextTestCase):
    def test_rpc_url_path_and_query_are_removed(self):
        url = "https://base-sepolia.g.alchemy.com/v2/SECRETKEY123?x=1"
        ctx = self.ctx("baseSepolia", environ={"BASE_SEPOLIA_RPC_URL": url})
        text = f"HTTPSConnectionPool: Max retries exceeded with url: {url} (Caused by ...)"
        out = ctx.redact(text)
        self.assertNotIn("SECRETKEY123", out)
        self.assertIn("base-sepolia.g.alchemy.com", out)

    def test_every_configured_rpc_url_is_redacted(self):
        env = {"BASE_SEPOLIA_RPC_URL": "https://base.example/key/BASEKEY"}
        out = self.ctx("localhost", environ=env).redact("x https://base.example/key/BASEKEY y")
        self.assertNotIn("BASEKEY", out)

    def test_signing_key_is_redacted(self):
        ctx = self.ctx("baseSepolia", environ={"TESTNET_PRIVATE_KEY": FRESH_KEY})
        self.assertNotIn(FRESH_KEY[2:], ctx.redact(f"bad key {FRESH_KEY}"))

    def test_plain_text_is_untouched(self):
        self.assertEqual(self.ctx().redact("execution reverted"), "execution reverted")


if __name__ == "__main__":
    unittest.main()


class ImportTimeTests(unittest.TestCase):
    """Importing the config never pins a process to a bad shell setting."""

    def _run(self, code: str, network: str) -> "subprocess.CompletedProcess":
        import os
        import subprocess

        env = {**os.environ, "AI_AUDIT_NETWORK": network}
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(Path(__file__).resolve().parents[1]),
            env=env, capture_output=True, text=True, timeout=60,
        )

    def test_an_unknown_shell_network_does_not_break_an_explicit_flag(self):
        done = self._run(
            "from core.config import activate_network; "
            "print(activate_network('localhost').network)",
            "sepoila",
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout.strip(), "localhost")

    def test_an_unknown_shell_network_still_fails_loudly_without_a_flag(self):
        done = self._run("from core.config import activate_network; activate_network()",
                         "sepoila")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("sepoila", done.stderr)
