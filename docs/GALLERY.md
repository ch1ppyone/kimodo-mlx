# Kimodo MLX — Pure Demo

[Quick start](../README.md#quick-start) · [How to reproduce](PURE_DEMO.md) · [Motion hashes](../reports/pure_demo.json) · [GIF hashes](../media/sha256.json)

Each pair uses the same prompt, duration, seed and step count. The models have different input dimensions, so a shared seed does not imply identical noise. Each GIF shows synchronized front and side views of the generated SOMA skeleton. Playback uses every second source frame at 15 fps. Open a GIF for full size.

[Jump](#jump) · [Wave](#wave) · [Walk](#walk) · [Run and stop](#run-and-stop) · [Dance](#dance)

## Jump

**A person jumps over a small obstacle.** · 3 s · 50 steps · seed 87

| SOMA RP | SOMA RP ArdyRep |
|:--:|:--:|
| [![SOMA RP jump](../media/soma-rp-v1.2/jump.gif)](../media/soma-rp-v1.2/jump.gif) | [![ArdyRep jump](../media/soma-rp-ardyrep-v1.2/jump.gif)](../media/soma-rp-ardyrep-v1.2/jump.gif) |

## Wave

**A person waves their right hand.** · 3 s · 50 steps · seed 21

| SOMA RP | SOMA RP ArdyRep |
|:--:|:--:|
| [![SOMA RP wave](../media/soma-rp-v1.2/wave.gif)](../media/soma-rp-v1.2/wave.gif) | [![ArdyRep wave](../media/soma-rp-ardyrep-v1.2/wave.gif)](../media/soma-rp-ardyrep-v1.2/wave.gif) |

## Walk

**A person walks forward naturally.** · 5 s · 50 steps · seed 42

| SOMA RP | SOMA RP ArdyRep |
|:--:|:--:|
| [![SOMA RP walk](../media/soma-rp-v1.2/walk.gif)](../media/soma-rp-v1.2/walk.gif) | [![ArdyRep walk](../media/soma-rp-ardyrep-v1.2/walk.gif)](../media/soma-rp-ardyrep-v1.2/walk.gif) |

## Run and stop

**A person runs and gradually stops.** · 4 s · 40 steps · seed 13

| SOMA RP | SOMA RP ArdyRep |
|:--:|:--:|
| [![SOMA RP run and stop](../media/soma-rp-v1.2/run.gif)](../media/soma-rp-v1.2/run.gif) | [![ArdyRep run and stop](../media/soma-rp-ardyrep-v1.2/run.gif)](../media/soma-rp-ardyrep-v1.2/run.gif) |

## Dance

**A person dances energetically.** · 4 s · 45 steps · seed 95

| SOMA RP | SOMA RP ArdyRep |
|:--:|:--:|
| [![SOMA RP dance](../media/soma-rp-v1.2/dance.gif)](../media/soma-rp-v1.2/dance.gif) | [![ArdyRep dance](../media/soma-rp-ardyrep-v1.2/dance.gif)](../media/soma-rp-ardyrep-v1.2/dance.gif) |

## Check the motion

From the source checkout after setup, run the following command. It generates ten NPZ files and compares three decoded arrays per take with the stored SHA-256 values.

```sh
python scripts/pure_demo.py --out outputs/replay --check
```

Both views follow horizontal pelvis travel. Use the side view to inspect foot placement and the front view to compare limb motion. [How the GIFs are rendered](PURE_DEMO.md#how-the-gifs-are-rendered)

[Return to README](../README.md)
