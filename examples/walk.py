"""One resident pipeline, two prompts and three file formats."""

from kimodo_mlx import Pipeline


def main():
    pipe = Pipeline()
    clip = pipe.generate("A person walks forward naturally.", duration=5, steps=50, seed=42)
    for fmt in ("npz", "json", "bvh"):
        pipe.save(clip, "outputs/walk." + fmt)
    wave = pipe.generate("A person waves their right hand.", duration=3, seed=21)
    pipe.save(wave, "outputs/wave.npz")


if __name__ == "__main__":
    main()
