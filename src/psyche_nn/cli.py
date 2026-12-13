import argparse
import logging
from pathlib import Path
import signal

import pandas as pd

from .artifacts import atomic_write
from .config import load_config


def main(argv=None):
    parser = argparse.ArgumentParser(description="PSYCHE-D neural-network experiments")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="Run phase 1, then optionally the phase-2 full grid for its test-top-three sources")
    run_parser.add_argument("--config", default="configs/default.json")
    run_parser.add_argument("--phase", choices=["1", "2", "all"], default="1",
                            help="1: phase 1 only (default); 2: phase 2 from completed phase 1; all: both sequentially")
    run_parser.add_argument("--output", help="Override output_dir (fresh directory for a changed config)")
    infer = commands.add_parser("predict", help="Predict from a best.pt, without fitting anything")
    infer.add_argument("--model", required=True)
    infer.add_argument("--data", required=True)
    infer.add_argument("--output", required=True)
    infer.add_argument("--batch-size", type=int, default=512)
    summarize = commands.add_parser("summarize", help="Rank saved models by test metrics without training")
    summarize.add_argument("--output", required=True, help="Existing experiment output directory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.captureWarnings(True)
    log = logging.getLogger("psyche_nn")
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM, interrupt)
    try:
        if args.command == "run":
            from .pipeline import run
            config = load_config(args.config)
            if args.output:
                config["output_dir"] = str(Path(args.output).resolve())
            run(config, phase=args.phase)
        elif args.command == "summarize":
            from .reporting import write_test_ranking
            path = write_test_ranking(args.output)
            from .comparison import write_comparison
            write_comparison(args.output)
            log.info("Saved test ranking to %s", path)
        else:
            from .training import load_predictor, predict_tensor, prediction_frame
            if args.batch_size < 1:
                raise ValueError("batch-size must be positive")
            frame = pd.read_parquet(args.data)
            model, prep, metadata = load_predictor(args.model)
            p = predict_tensor(model, prep.transform(frame), args.batch_size, "cpu")
            out = prediction_frame(frame, p, metadata["phase"])
            path = Path(args.output)
            if path.suffix == ".csv":
                atomic_write(path, lambda tmp: out.to_csv(tmp, index=True))
            else:
                atomic_write(path, lambda tmp: out.to_parquet(tmp, index=True))
            log.info("Saved %d predictions to %s", len(out), path)
        return 0
    except KeyboardInterrupt:
        log.warning("Interrupted. Completed stages are safe; unfinished stage restarts at epoch 1 on the next run.")
        return 130
    except Exception:
        log.exception("Run failed; completed stages remain saved")
        return 1
