"""Deploy the recommender on Modal (serverless).

One-time: upload processed data + artifacts to a Modal Volume
    modal volume create recsys-artifacts
    modal volume put recsys-artifacts data/processed /processed
    modal volume put recsys-artifacts artifacts /artifacts

Train on a GPU in the cloud instead (optional):
    modal run modal_app.py::train_remote

Serve:
    modal serve modal_app.py      # dev URL with hot reload
    modal deploy modal_app.py     # permanent URL
"""
import modal

app = modal.App("movie-recommender")
volume = modal.Volume.from_name("recsys-artifacts", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements("requirements.txt")
    .add_local_python_source("recsys")
    .add_local_dir("frontend", "/root/frontend")
)

ENV = {"RECSYS_PROCESSED": "/vol/processed", "RECSYS_ARTIFACTS": "/vol/artifacts"}


@app.function(image=image, volumes={"/vol": volume}, env=ENV, min_containers=0,
              scaledown_window=300, memory=4096)
@modal.asgi_app()
def web():
    from recsys.serve import app as fastapi_app, state
    state()  # load artifacts at container start ("cold start")
    return fastapi_app


@app.function(image=image, volumes={"/vol": volume}, gpu="T4", timeout=6 * 3600, memory=32768)
def train_remote(epochs: int = 20):
    """Expects raw CSVs uploaded to /vol/raw (modal volume put recsys-artifacts data/raw /raw)."""
    import subprocess
    subprocess.run(["python", "-m", "recsys.cli", "all", "--raw", "/vol/raw",
                    "--processed", "/vol/processed", "--artifacts", "/vol/artifacts",
                    "--results", "/vol/results", "--epochs", str(epochs), "--ablation"], check=True)
    volume.commit()
