"""Settings shared by every module. Nothing here talks to the network or reads files."""
import os

# all data lives on /bigtemp (root disk and home quota are near full); a test sets PIPELINE_DATA to a scratch dir
DATA = os.environ.get("PIPELINE_DATA", "/bigtemp/nkw3mr/radar_deployment/eval_data/pipeline")

# sources the pipeline uses. Development phase: PubMed only. Adding a source = a module in sources/ + its name here.
SOURCES = ["pubmed"]

NCBI_TOOL = "bioxplorer_pipeline"        # E-utilities tool name; no email is ever sent
USER_AGENT = "bioxplorer-pipeline/0.1"
