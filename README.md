# Kira in the Network

A simulation of deduction inspired by *Death Note*. Kira hides in a small social network, kills, and plants false evidence. Two AI detectives watch the same network and try to work out who it is, each with a different technique.

![Network graph with Kira in red, a victim in black, and the suspicion score each detective gave to every person](docs/screenshot.png)

## The two detectives

| Detective | Technique | What it looks at |
| :-- | :-- | :-- |
| **L** | Best-first search inspired by A* | Contact with the latest victim, false statements, planted evidence |
| **Near** | Logic rules in Prolog ([`rules.pl`](rules.pl)) | Lies, contact with several victims, people who talk to many and declare little |

Each turn people interact, Kira may kill or frame someone, everyone declares whom they met (sometimes lying), and the detectives update their suspicions.

## Who is better?

Result over 1000 games per setting, compared with accusing a random survivor:

| Setting | L | Near | Random |
| :-- | --: | --: | --: |
| 10 people, 5 turns | 66% | 82% | 14% |
| 20 people, 10 turns | 69% | 98% | 7% |

Run `python evaluate.py` to repeat the measurement.

## Run it

You need Python 3.10 or later and [SWI-Prolog](https://www.swi-prolog.org/Download.html).

```
pip install -r requirements.txt
streamlit run app.py
```

## Limits

- Both detectives know every real interaction, so they can check statements against the truth. Real investigators cannot.
- Kira chooses at random and does not learn from the detectives.
- L has no goal state, so its search is inspired by A* rather than a full A*.

The first version, with a Q-learning Kira and more experiments, is in [`legacy`](legacy). Its interface is in Italian.

## Authors

University project by [AidenOXis](https://github.com/AidenOXis) and AibsK. The later clean-up, bug fixes, `evaluate.py` and this README were made with Claude (Anthropic).

## License

[Apache 2.0](LICENSE)
