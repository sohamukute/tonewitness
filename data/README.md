# What belongs in this folder

Songs and recordings are not in the repository, because their licences do not allow passing them on. The programs also keep their compiled helpers here and everything they work out from the sound, so the folder has to exist.

| Folder | Set | Where it comes from |
|---|---|---|
| `fma_small/` | 600 clips of 30 s from the Free Music Archive | `python3 -I data/fetch_fma.py data/fma_small 600 0` |
| `fma_small_rest/` | the other clips of that set, all in one folder | [fma_small.zip](https://os.unil.cloud.switch.ch/fma/fma_small.zip) |
| `dl_fma_metadata/` | titles and artists of the clips, needed to pick the takes | [fma_metadata.zip](https://os.unil.cloud.switch.ch/fma/fma_metadata.zip) |
| `fma_takes/` | live and studio versions of the same songs | `python3 tests/takes.py pick`, then `python3 -I data/fetch_fma.py data/fma_takes results/takes/takes_fetch.txt` |
| `itunes_previews/` | previews of sped-up releases and their originals | `data/fetch_previews.py`; which ones were taken is in `results/c16/c16_pairs*.csv` |
| `dl_sdrr/` | SD-RR, real phone recordings. Unpack to `sdrr/SD-RR-v1.0/`, with `manifest.csv` next to the two folders. Which songs were kept closed is in `tests/sdrr_split.json` | [Zenodo 22169646](https://zenodo.org/records/22169646) |
| `dl_london/`, `dl_athens/`, `dl_noise/`, `dl_church/`, `dl_mit/`, `dl_echothief/` | phone recordings from London and Athens, noise, measured rooms | `python3 -I data/fetch_more.py` |
| `dl_shops/audio/` | sound of grocery shops, TUT Acoustic Scenes 2016 | [Zenodo 45739](https://doi.org/10.5281/zenodo.45739) and its evaluation set |
| `dl_shopradio/` | adverts from the loudspeaker tapes of shops | Internet Archive: [`kmart_adverts/`](https://archive.org/details/KmartOctober1989AdvertsOnly), [`kmart_pharmacy/`](https://archive.org/details/KmartPharmacySpots1970s), [`familydollar2025/`](https://archive.org/details/familydollarmusicfall2025) |
| `dl_realshop/` | films from real shops and seven hours of their radio, only for the looks `tests/look_*.py` | [Internet Archive](https://archive.org/details/Walmart-Radio), the films by a search there |

All other folders are made by the scripts. Each script says in its first lines what it does and how to start it.
