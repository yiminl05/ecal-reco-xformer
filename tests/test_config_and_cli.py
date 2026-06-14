import ast
import importlib.util
import os
import re
import tempfile
import unittest
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


from config import TrainingConfig


class ConfigAndCliTests(unittest.TestCase):
    def test_train_cli_only_exposes_config(self):
        from train import build_parser

        parser = build_parser()
        exposed_options = {
            option
            for action in parser._actions
            for option in action.option_strings
            if option not in {"-h", "--help"}
        }
        self.assertEqual(exposed_options, {"--config"})

    def test_resolve_path_expands_environment_variables(self):
        os.environ["ECAL_TRANS_TEST_TMP"] = "tmp_ecal_trans_test_dir"
        resolved = TrainingConfig.resolve_path("$ECAL_TRANS_TEST_TMP")
        self.assertTrue(str(resolved).endswith("tmp_ecal_trans_test_dir"))

    def test_to_dict_contains_new_config_fields(self):
        config = TrainingConfig()
        config_dict = config.to_dict()
        self.assertIn("geopath", config_dict)
        self.assertIn("num_workers", config_dict)
        self.assertIn("max_epochs", config_dict)
        self.assertIn("plateau_patience", config_dict)
        self.assertIn("plateau_min_delta", config_dict)

    def test_validate_rejects_negative_num_workers(self):
        config = TrainingConfig()
        config.num_workers = -1
        with self.assertRaises(ValueError):
            config.validate()

    def test_auto_output_dir_is_always_incremented(self):
        common_source = (SRC / "utils" / "common.py").read_text(encoding="utf-8")
        tree = ast.parse(common_source)
        target_func = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "get_next_output_dir"
        )
        fn_src = ast.get_source_segment(common_source, target_func)
        namespace = {"Path": Path, "re": re}
        exec(fn_src, namespace)
        get_next_output_dir = namespace["get_next_output_dir"]

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir) / "run"
            first = get_next_output_dir(base)
            self.assertEqual(first.name, "run_0001")
            first.mkdir(parents=True, exist_ok=True)

            second = get_next_output_dir(base)
            self.assertEqual(second.name, "run_0002")

    def test_train_has_auto_stop_when_epochs_is_none(self):
        train_source = (SRC / "train.py").read_text(encoding="utf-8")
        self.assertIn("auto_stop_mode = args.epochs is None", train_source)
        self.assertIn("plateau_patience", train_source)
        self.assertIn("plateau_min_delta", train_source)
        self.assertIn('_PROJECT_ROOT = Path(__file__).resolve().parents[1]', train_source)
        self.assertIn('logs_dir = _PROJECT_ROOT / "logs"', train_source)
        self.assertIn("plot_test_diagnostics", train_source)
        self.assertNotIn("torchrun", train_source)
        self.assertNotIn("DistributedDataParallel", train_source)

    def test_train_parser_does_not_expose_root_dir_or_geopath_flags(self):
        train_source = (SRC / "train.py").read_text(encoding="utf-8")
        self.assertNotIn('"--root-dir"', train_source)
        self.assertNotIn('"--geopath"', train_source)
        self.assertNotIn('"--batch-size"', train_source)
        self.assertNotIn('"--lr"', train_source)
        self.assertNotIn('"--epochs"', train_source)
        self.assertIn('_DEFAULT_CONFIG_FILE = Path(__file__).resolve().parent / "config" / "config.py"', train_source)

    def test_plotting_module_has_efficiency_plot(self):
        from plotting import plot_efficiency_vs_et, plot_resolution_vs_et

        self.assertTrue(callable(plot_efficiency_vs_et))
        self.assertTrue(callable(plot_resolution_vs_et))


if __name__ == "__main__":
    unittest.main()
