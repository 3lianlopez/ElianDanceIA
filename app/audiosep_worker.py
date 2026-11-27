import os
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Uso: audiosep_worker.py <entrada.wav> <salida.wav>")

    audiosep_source = Path(
        os.environ.get("ELIANDANCE_AUDIOSEP_SOURCE", Path.cwd())
    ).resolve()
    checkpoint_path = (
        audiosep_source / "checkpoint" / "audiosep_base_4M_steps.ckpt"
    )
    input_path = Path(sys.argv[1]).resolve()
    output_path = Path(sys.argv[2]).resolve()
    os.chdir(audiosep_source)
    sys.path.insert(0, str(audiosep_source))

    import numpy as np
    import torch

    torch.serialization.add_safe_globals(
        [
            np.core.multiarray.scalar,
            np.dtype,
            np.ndarray,
            np.core.multiarray._reconstruct,
            type(np.dtype("float64")),
        ]
    )

    import models.CLAP.open_clip.factory as factory

    original_load_state_dict = factory.load_state_dict

    def load_state_dict_compat(*args, **kwargs):
        state = original_load_state_dict(*args, **kwargs)
        state.pop("text_branch.embeddings.position_ids", None)
        return state

    factory.load_state_dict = load_state_dict_compat

    from pipeline import build_audiosep, separate_audio

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_audiosep(
        str(audiosep_source / "config" / "audiosep_base.yaml"),
        str(checkpoint_path),
        device,
    )
    separate_audio(
        model,
        str(input_path),
        "music",
        str(output_path),
        device,
        use_chunk=True,
    )


if __name__ == "__main__":
    main()
