# Status weryfikacji komponentów

Ten dokument jawnie rozdziela elementy przetestowane na żywo na maszynie CPU bez GPU od elementów, których nie można było zweryfikować bez docelowego sprzętu GPU, systemu macOS lub płatnych kont chmurowych.

## Tabela weryfikacji

| Obszar / Komponent | Status | Zakres weryfikacji i uwagi |
|---|---|---|
| `mltk doctor` (diagnoza środowiska) | Przetestowane (CPU + testy jednostkowe) | Przetestowane na żywo na Linux CPU; ścieżki NVIDIA CUDA, AMD ROCm, Apple Silicon MPS oraz braki dysku/pakietów pokryte testami jednostkowymi z wstrzykiwanymi profilami. |
| `catalog/methods.yaml` i `mltk select` | Przetestowane | Zweryfikowane testami automatycznymi: wszystkie 13 rodzin metod (96 kart, w tym rodzina narzędziowa `frameworks`), karty ze statusem oraz scenariusze decyzyjne (w tym `nie trenuj`, `najpierw popraw dane`, `za mało sprzętu`, brak zgody na koszt). |
| Karty frameworków i technik dodatkowych (Unsloth, Axolotl, TRL, LLaMA-Factory, `peft`, MLX, lm-eval, serwowanie, sędzia LLM; techniki: LongLoRA, VeRA, warianty LoRA, NEFTune, QAT, RLVR, etykietowanie przez duży model, stabilność, optymalizatory) | **Tylko opis** | Karty opisowe oparte na publicznej dokumentacji i paperach; bez szablonów config i testów lokalnych. |
| Nowe gałęzie decyzyjne selektora (R05C preferencje < 8 GB, R06B klasyfikacja tekstu enkoder+PEFT, R06M Apple MPS) i pole `accelerator` | Przetestowane | Reguły pokryte testami jednostkowymi oraz gotowymi zapytaniami w `examples/` (mapa scenariuszy w `examples/README.md`). Rzeczywiste zachowanie na fizycznym Macu MPS wymaga smoke testu na miejscu. |
| `mltk dataset-eval` (bramka jakości danych) | Przetestowane | Zweryfikowane testami na celowo wprowadzonych błędach schematu, dokładnych i bliskich duplikatach, wyciekach między podziałami (także po zmianie wielkości liter/spacji), niezbalansowaniu klas i wzorcach PII. |
| `mltk plan` (planer konfiguracji i OOM fallback) | Przetestowane | Zweryfikowane na profilach sprzętu (CPU, 8 GB, 24 GB, 80 GB), 3 profilach jakości, rekalibracji z realnego `sec/step`, kolejności reakcji na OOM i bramce kosztowej chmury. |
| `mltk train`, `mltk resume-test`, `scripts/train_ctl.sh` | Przetestowane (CPU) | Zweryfikowane: baseline przed krokiem 1, smoke test, atomowe checkpointy (retencja 3), `SIGTERM` -> kod `75`, znacznik `DONE`, blokada cichego startu od zera (`ResumeError`) i parytet wag między biegiem ciągłym a przerwanym. Po poprawkach panelu: wersja kodu trenera w checkpoincie i fingerprint (`TRAINER_CODE_VERSION`), stany RNG CUDA w checkpoincie, ignorowanie drugiego sygnału w trakcie zapisu oraz sprzątanie osieroconych plików tymczasowych (ścieżki GPU pokryte testami jednostkowymi, nie żywym biegiem na karcie). |
| `mltk export` i przykład `mltk e2e` (`configs/llm/cpu_tiny_lora_e2e.yaml`) | Przetestowane (CPU) | Przetestowane na żywo end-to-end na małym modelu edukacyjnym na CPU wraz ze świeżym wczytaniem i próbną inferencją. |
| Hook prywatności (`hooks/privacy-guard.py`) i `scripts/secret_scan.py` | Przetestowane | Zweryfikowane testami blokowania `private_data/` (dla `Read` i `Bash`), przepuszczania zwykłych plików oraz wykrywania wstrzykniętych wzorców kluczy. |
| Struktura pluginu (11 skilli, 9 person, manifest, `claude plugin validate .`) | Przetestowane | Zweryfikowane przez `pytest tests/test_plugin_structure.py` oraz `claude plugin validate .`. |
| Materiały dydaktyczne (`docs/glossary.md`, `examples/` z 11 scenariuszami) | Przetestowane (testy struktury) | Wszystkie przykładowe zapytania JSON przechodzą walidację schematu `SelectionRequest` i są objęte testami braku śladów prywatnych; treść merytoryczna zweryfikowana review, bez żywego uruchomienia każdego scenariusza na docelowym sprzęcie. |
| Trening LLM na GPU NVIDIA (CUDA, Ampere+, `bf16`, Flash Attention, Axolotl, Unsloth) | **Nieprzetestowane lokalnie** | Szablony w `configs/llm/` oparte na zweryfikowanej dokumentacji i przypiętych wersjach pakietów; wymagają smoke testu i `mltk resume-test` na docelowej karcie NVIDIA. |
| Trening LLM na GPU AMD (ROCm: Axolotl, Unsloth) | **Nieprzetestowane lokalnie** | Wspierane przez dokumentację Axolotl i Unsloth, lecz nieuruchamiane na fizycznej karcie AMD. Wymagany smoke test przed pełnym treningiem. |
| Trening LLM na Apple Silicon / Mac (MPS: LoRA fp32/fp16, bez QLoRA 4-bit; MLX przez Unsloth) | **Nieprzetestowane lokalnie** | Sonda `mltk doctor` (MPS, pamięć współdzielona ~0.75 RAM) i gałąź decyzyjna R06M selektora są przetestowane testami jednostkowymi; sam trening na docelowym Macu wymaga smoke testu, `mltk resume-test` i weryfikacji pamięci zunifikowanej. |
| Moduł obrazów (`configs/vision/`, PyTorch, `timm`, `MONAI`) | **Nieprzetestowane** | W pierwszym wydaniu dostępne są karty metod i szablony startowe oznaczone jako `szablon nieprzetestowany`. |
| Moduł tabel i sygnałów (`configs/tabular_signals/`) | **Nieprzetestowane** | W pierwszym wydaniu dostępne są karty metod i lekkie szablony startowe oznaczone jako `szablon nieprzetestowany`. |
| Zdalne MCP (Hugging Face OAuth, W&B MCP, RunPod MCP) oraz eksport GGUF | **Nieprzetestowane lokalnie** | Adresy i wymagania zweryfikowane w dokumentacji dostawców (`docs/mcp-setup.md`), ale nieuruchamiane na żywo z prywatnymi kontami ani płatnymi podami. |
| `mltk decontaminate` (bramka dekontaminacji) | Przetestowane (CPU + testy) | MinHash-LSH wykrywa wyciek pytań eval do zbioru treningowego; raport PASS/FAIL nie ujawnia pełnych tekstów (tylko krótkie prefiksy). Zweryfikowane na celowo wprowadzonych wyciekach oraz na zbiorach rozłącznych; FAIL kończy komendę kodem błędu. |
| `mltk synthesize` (dane syntetyczne offline) | Przetestowane (CPU + testy) | Deterministyczny szkielet par prompt-response (tryby SFT i DPO) z wierszy JSONL; w pełni offline, bez modelu i bez chmury; determinizm seeda pokryty testami. |
| `mltk eval` (metryki poza eval_loss) | Przetestowane (CPU + testy) | Ocena biegu na metrykach domeny liczonych z artefaktów biegu; brak artefaktów kończy się jawnym odrzuceniem, nie cichym sukcesem. |
| `mltk quantize` (ścieżka bez backendu) | Przetestowane (CPU + testy) | Bez zainstalowanego backendu kwantyzacji komenda zapisuje `QUANTIZE_TEMPLATE.md` ze statusem SKIPPED (instrukcja krok po kroku, nie błąd); nieobsługiwany wybór backendu jest odrzucany jawnie; bramka regresji metryk 2 procent zdefiniowana w kodzie. |
| `mltk launch` (generowanie planu uruchomienia) | Przetestowane (CPU + testy) | Generuje pliki planu SkyPilot (YAML) i Slurm (sbatch) także wtedy, gdy narzędzia są niedostępne w środowisku; backend local dostępny zawsze; komenda nigdy sama nie startuje nic płatnego (koszt to jawna decyzja człowieka). |
| `mltk hpo` (pętla HPO z fallbackiem siatki) | Przetestowane (CPU + testy) | Bez pakietu Optuna działa deterministyczny fallback siatki parametrów; zweryfikowane kierunki optymalizacji, przestrzeń siatki i wybór backendu. |
| `mltk status` (przegląd katalogu `runs/`) | Przetestowane (CPU + testy) | Lista biegów ze stanem, manifestami i decyzjami eval po kolei; pusty katalog `runs/` obsługiwany poprawnie. |
| `HELP.md` (samouczek dla początkujących) | Przetestowane (testy struktury) | Testy pilnują, że samouczek wymienia wszystkie komendy (decontaminate, synthesize, quantize, launch, hpo, status, loop, eval, export, train) i nie zawiera znaku em-dash; treść merytoryczna zweryfikowana review. |
| Frontier Packs (walidacja metod przez runnery) | Przetestowane (CPU + testy) | Runnery `runner_verl.py` (pack-agentic-rl), `runner_torchtitan.py` (pack-pretrain), `runner_lerobot.py` (pack-robotics), `runner_graph_sciml.py` (pack-graph-sciml): zadeklarowane w config YAML metody są akceptowane, nieznane odrzucane; wynik to plan JSON; pokryte też obecność `pyproject.toml`, `recipe.yaml` i rozdzielczość runtime uv. |
| `mltk quantize` z realnym backendem TorchAO int8 | **Nieprzetestowane lokalnie** | Pakiet torchao nieobecny w środowisku testowym; przetestowana jest ścieżka SKIPPED i logika bramki regresji; realna kwantyzacja wymaga smoke testu na maszynie z backendem i porównaniem metryk przed/po. |
| `mltk hpo` z realną Optuną (TPE) | **Nieprzetestowane lokalnie** | Pakiet optuna nieobecny w środowisku testowym; przetestowany jest wyłącznie deterministyczny fallback siatki; realne badanie TPE wymaga środowiska z Optuną. |
| `mltk launch` realny start chmurowy (SkyPilot/Slurm) | **Nieprzetestowane lokalnie** | Brak narzędzi sky i sbatch w środowisku testowym; przetestowane jest wyłącznie generowanie plików planu; realny start wymaga zgody użytkownika i twardego limitu kosztu (`docs/cost-and-cloud-gpu.md`). |
| Realny trening frontier (veRL, TorchTitan, LeRobot) | **Nieprzetestowane lokalnie** | Wymagają fizycznych GPU i własnych izolowanych środowisk (runtime uv/OCI); lokalnie przetestowana jest wyłącznie walidacja metod i zwracanie planu JSON przez runnery. |
| Realne pakiety Graph-SciML (PyG, DoWhy, PyMC) | **Nieprzetestowane lokalnie** | Walidacja metod runnera `pack-graph-sciml` jest przetestowana testami; realne pakiety grafowe, kauzalna i bayesowska nie były uruchamiane lokalnie. |

## Jak korzystać z elementów nieprzetestowanych

Dla każdej pozycji oznaczonej jako **Nieprzetestowane** lub **Nieprzetestowane lokalnie** zachowaj pełną ostrożność:

1. Zacznij od `mltk doctor` na docelowej maszynie.
2. Uruchom krótki smoke test na kilku krokach przed długim biegiem.
3. Wykonaj test „przerwij i wznów” na docelowym środowisku.
4. W przypadku chmury pilnuj zgody, limitu kosztu i zatrzymania instancji (`docs/cost-and-cloud-gpu.md`).
