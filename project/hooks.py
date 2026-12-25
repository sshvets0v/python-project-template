"""Kedro hooks for experiment metadata and run logging."""

import logging
import os
import tempfile
from pathlib import Path
from time import perf_counter

import mlflow
from kedro.framework.hooks import hook_impl
from mlflow.data.dataset_source_registry import resolve_dataset_source
from mlflow.data.meta_dataset import MetaDataset
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)
_project = logging.getLogger("project")


class ExperimentMetadataHook:
    @hook_impl(hookwrapper=True)
    def before_pipeline_run(self, pipeline, catalog):

        outcome = yield
        outcome.get_result()
        if mlflow.active_run() is None:
            return

        parameters = catalog.load("parameters")
        tags = {}
        raw_inputs = sorted(name for name in pipeline.inputs() if name.endswith("@raw"))
        if "dataset_name" in parameters:
            tags["dataset"] = parameters["dataset_name"]
            mlflow.log_param("dataset_name", parameters["dataset_name"])
        elif raw_inputs:
            tags["dataset"] = ",".join(name.removesuffix("@raw") for name in raw_inputs)
        if "target_col" in parameters:
            tags["target_col"] = parameters["target_col"]
        if parameters.get("run_purpose"):
            tags["purpose"] = parameters["run_purpose"]
        if parameters.get("run_description"):
            tags["mlflow.note.content"] = parameters["run_description"]
        if tags:
            mlflow.set_tags(tags)
        for dataset_name in raw_inputs:
            config = catalog.config_resolver.resolve_pattern(dataset_name)
            filepath = config["filepath"]

            if "://" not in filepath:
                filepath = str(Path(filepath).resolve())

            dataset = MetaDataset(
                name=parameters.get("dataset_name", dataset_name.removesuffix("@raw")),
                source=resolve_dataset_source(filepath),
            )

            mlflow.log_input(dataset, context="raw")

    @hook_impl
    def after_node_run(self, outputs):
        if mlflow.active_run() is None:
            return

        for name, model in outputs.items():
            if name.endswith("@regression_model"):
                mlflow.set_tag("model_type", type(model).__name__)


class RunLoggingHook:
    """Collect project logs for one Kedro pipeline, including its failure traceback."""

    def __init__(self):
        self._file_handler = None
        self._mlflow_destination = None
        self._existing_run_id = None

    @hook_impl(trylast=True)
    def after_context_created(self, context):
        config = getattr(context, "mlflow", None)
        self._existing_run_id = config.tracking.run.id if config else None

    @hook_impl(wrapper=True, tryfirst=True)
    def before_pipeline_run(self, run_params):
        # Let kedro-mlflow open its run before attaching the journal.

        existing = mlflow.active_run() is not None or "MLFLOW_RUN_ID" in os.environ
        result = yield
        self._close()

        try:
            path = Path(tempfile.mkdtemp(prefix="kedro-run-")) / "pipeline.log"
            handler = logging.FileHandler(path, encoding="utf-8")
        except OSError:
            logger.warning("Could not create pipeline.log", exc_info=True)
            return result

        fmt = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
        handler.setFormatter(logging.Formatter(fmt))
        self._file_handler = handler
        self._level = _project.level
        if not _project.isEnabledFor(logging.INFO):
            _project.setLevel(logging.INFO)
        _project.addHandler(handler)
        self._started = perf_counter()

        names = run_params.get("pipeline_names") or ["__default__"]
        logger.info("Pipeline started: %s", ", ".join(names))
        run = mlflow.active_run()
        self._mlflow_destination = None
        if run and not existing and not self._existing_run_id:
            self._mlflow_destination = (mlflow.get_tracking_uri(), run.info.run_id)
        return result

    @hook_impl
    def before_node_run(self, node):
        logger.info("Node started: %s", node.name)

    @hook_impl
    def after_node_run(self, node):
        logger.info("Node completed: %s", node.name)

    def _close(self):
        if self._file_handler:
            _project.removeHandler(self._file_handler)
            _project.setLevel(self._level)
            self._file_handler.close()
            self._file_handler = None

    def _finish(self, error=None):
        if not self._file_handler:
            return
        path = Path(self._file_handler.baseFilename)
        duration = perf_counter() - self._started
        try:
            if error is None:
                logger.info("Pipeline completed in %.3f seconds", duration)
            else:
                logger.error("Pipeline failed after %.3f seconds", duration, exc_info=error)
        finally:
            self._close()

        # The plugin may already have closed the run by now.
        if self._mlflow_destination:
            uri, run_id = self._mlflow_destination
            try:
                MlflowClient(tracking_uri=uri).log_artifact(run_id, str(path), artifact_path="logs")
            except Exception:  # Preserve the pipeline outcome.
                logger.warning("Upload failed. Local journal: %s", path, exc_info=True)
                return
            try:
                path.unlink()
                path.parent.rmdir()
            except OSError:
                logger.warning("Could not remove temporary journal: %s", path)
        else:
            logger.warning("Local pipeline journal: %s", path)

    @hook_impl
    def after_pipeline_run(self):
        self._finish()

    @hook_impl
    def on_pipeline_error(self, error):
        self._finish(error)
