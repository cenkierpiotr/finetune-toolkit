# Samouczek finetune-toolkit: pomoc dla początkujących

Narzędzie to koszyk metod treningowych ML (uczenie maszynowe) z bramkami bezpieczeństwa. Nie trzeba mieć GPU. Nic nie uruchomi płatnych zasobów ani nie nadpisze plików bez pytania.

## Zanim zaczniesz (krok 0)

```bash
git clone <adres-repozytorium> finetune-toolkit
cd finetune-toolkit
bash scripts/install.sh          # tworzy .venv i instaluje przypięte wersje
```

Po instalacji używaj komendy z wirtualnego środowiska, np. `.venv/bin/mltk doctor`. Alternatywnie aktywuj środowisko: `source .venv/bin/activate`, a potem pisz krótko `mltk ...`. Każda komenda z tego pliku działa w obu wariantach; pełna forma `python -m mltk.cli` wymaga, by package mltk był widoczny dla Pythona (zapewnia to instalacja w kroku 0).

## Najprostszy start: jedna komenda (10 minut)

```bash
mltk e2e --work-dir runs/e2e_tiny_demo
```

Ta komenda sama przeprowadzi pełny cykl na małym, edukacyjnym modelu na CPU: bramka danych, baseline, smoke test, test przerwij-i-wznów, trening, ewaluacja, eksport i test inferencji. Nie potrzeba do niej własnych plików ani GPU. Zanim ruszysz dalej, uruchom ją jako pierwszy trening.

## Od czego zacząć (5 minut)

```bash
mltk doctor --json
```
Ta komenda sprawdza komputer.

```bash
mltk dataset-eval --train examples/przyklad.jsonl --test examples/przyklad_val.jsonl --required-fields text,label --json
```
Ta komenda sprawdza twoje dane. Plik przyklad.jsonl to przykładowy zbiór treningowy, a przyklad_val.jsonl to zbiór kontrolny; oba są syntetyczne. Podmień ścieżki na swoje pliki.

```bash
mltk select --request-json examples/request_sft_qlora_8gb.json
```
Ta komenda podpowiada metodę treningu.

## Najczęstsze pytania

- **Czy potrzebuję GPU?** Nie. Narzędzie działa też na zwykłym komputerze. GPU może przyspieszyć pracę, ale nie jest wymagane.
- **Czy coś zapłacę?** Nie. Domyślnie nic nie uruchamia płatnych zasobów. Jeśli pojawi się opcja płatna, narzędzie zapyta przed użyciem.
- **Czy coś nadpisze moje pliki?** Nie bez pytania. Program nie nadpisuje plików bez twojej zgody. Przed zmianą pokaże, co chce zrobić.
- **Jak przerwać trening?** Użyj skrótu Ctrl+C w terminalu. Trening powinien się zatrzymać. Raporty z biegu zostaną zapisane.
- **Co gdy komenda nie działa?** Przeczytaj komunikat błędu. Sprawdź ścieżki do plików i wpisz komendę jeszcze raz. Jeśli błąd zostaje, uruchom najpierw komendę doctor.
- **Czy moje dane są bezpieczne?** Dane zostają na twoim komputerze. Narzędzie nie wysyła ich bez pytania. Przed treningiem dane przechodzą przez bramki bezpieczeństwa.
- **Ile muszę umieć programować?** Wystarczy podstawowa obsługa terminala. Komendy możesz kopiować i podmieniać ścieżki. Nie musisz pisać własnego kodu na start.

## Czym to się różni od zwykłego trenowania

- Kontrakt artefaktów JSON: każdy bieg zostawia pliki-raporty w ustalonym formacie JSON.
- Supervisor ze stop-loss: trening sam się zatrzyma, gdy wynik pogorszy się za bardzo.
- Bramki przed treningiem: złe dane nie wejdą do modelu, bo najpierw są sprawdzane.
- Eksport bez lock-inu: wagi da się wynieść do innych narzędzi.

## Ścieżka 1: pierwszy trening tekstowy na CPU

1. Sprawdź komputer.
```bash
mltk doctor --json
```
Otrzymasz raport o środowisku w formacie JSON.

2. Sprawdź dane treningowe i kontrolne.
```bash
mltk dataset-eval --train examples/przyklad.jsonl --test examples/przyklad_val.jsonl --required-fields text,label --json
```
Walidacja pokaże wynik, a jeśli masz własne dane, podmień przyklad.jsonl i przyklad_val.jsonl na swoje pliki.

3. Dobierz metodę treningu.
```bash
mltk select --request-json examples/request_sft_qlora_8gb.json
```
Zobaczysz rekomendowaną metodę dla swojego przypadku.

4. Policz budżet treningu.
```bash
mltk plan --profile zbalansowany --model-params-b 1.7 --method qlora --dataset-rows 5000 --avg-tokens 256 --time-budget-hours 2 --json
```
Otrzymasz plan z szacunkiem czasu i zasobów.

5. Wytrenuj mały model na CPU.
```bash
mltk train -- --run-dir runs/moj-pierwszy --train-file examples/przyklad.jsonl --val-file examples/przyklad_val.jsonl --max-steps 60 --batch-size 2
```
Trening ruszy; jeśli brakuje bibliotek, doctor powie jak je dodać, a trening możesz przerwać Ctrl+C i wznowić.

6. Oceń model i wyeksportuj go.
```bash
mltk eval --run-dir runs/moj-pierwszy --json
mltk export --run-dir runs/moj-pierwszy --export-dir runs/moj-pierwszy/export
```
Otrzymasz wyniki oceny oraz katalog z wyeksportowanym modelem.

## Ścieżka 2: pętla eksperymentów (LOOP)

Pętla sama testuje warianty i zatrzymuje lepsze wersje. Wybierz tryb weights dla wag. Wybierz tryb prompt dla promptów.

```bash
mltk loop --target weights --work-dir runs/petla --train examples/przyklad.jsonl --val examples/przyklad_val.jsonl --budget-iters 3 --budget-seconds 120 --json
```

Podmień ścieżki na swoje. Wynik zapisuje się w pliku loop_summary.json. Sprawdź pole best_iteration oraz decision, które pokaże KEEP albo REVERT.

## Ścieżka 3: szukanie hiperparametrów (HPO)

Zamiast zgadywać parametry, program testuje ich kombinacje. Zainstalowana optuna daje lepsze wyniki. Bez optuny działa prosta siatka.

```bash
mltk hpo --trials 12 --run-dir runs/hpo --train examples/przyklad.csv --val examples/przyklad.csv --max-trial-s 60 --json
```

Dla danych tekstowych podaj jsonl, dla tabel podaj csv. Wynik zapisuje się w pliku hpo_result.json. Sprawdź pole best_params.

## Dane: sprawdzenie, wycieki, dane syntetyczne

Przed trenowaniem warto sprawdzić duplikaty i wycieki. Komenda `dataset-eval` raportuje problemy. Dekontaminacja chroni przed ocenianiem modelu na pytaniach, które widział w treningu.

```bash
mltk decontaminate --train examples/przyklad.jsonl --eval-questions examples/pytania.jsonl --json
```

Status PASS oznacza, że jest czysto. Status FAIL oznacza, że pytania eval wyciekły do treningu i trzeba je usunąć.

```bash
mltk synthesize --input examples/przyklad.jsonl --out examples/syntetyczne.jsonl --mode sft --json
```

Tworzy pary prompt-odpowiedź offline. Tryb dpo robi pary dobra-zła odpowiedź. Komenda jest deterministyczna: te same wejście i ziarno losowości dają ten sam plik wyjściowy.

## Kwantyzacja: mniejszy model, tańsze działanie

Kwantyzacja zmniejsza model, ale może pogorszyć jakość. Narzędzie mltk pilnuje progu regresji 2 procent. Bez odpowiednich bibliotek dostaniesz instrukcję krok po kroku zamiast błędu.

```bash
mltk quantize --model runs/moj-pierwszy/export --out runs/moj-pierwszy/int8 --method int8 --json
```

## Uruchomienie w chmurze (plan, nie koszt)

MLTK nigdy sam nie uruchamia płatnych instancji. Generuje tylko plik planu do przejrzenia. Start chmurą to zawsze twoja jawna decyzja.

```bash
mltk launch --backend skypilot --run-dir runs/moj-pierwszy --command "mltk train --resume" --json
```

## Przegląd twoich treningów

Komenda `status` pokazuje wszystkie biegi w katalogu `runs`. Widać stan, metrykę i decyzję.

```bash
mltk status --runs-dir runs --json
```

## Gdy coś nie działa

1. **Problem 1: trening wyrzuca błąd o pamięci (OOM).** Rozwiązanie: zmniejsz `--batch-size` albo `--max-steps`, np. `--batch-size 1 --max-steps 20`.
2. **Problem 2: przerwałem trening, jak wznowić.** Rozwiązanie: użyj tej samej komendy `train` z dodatkową flagą `--resume`.
3. **Problem 3: dataset-eval zwraca FAIL.** Rozwiązanie: raport pokazuje dlaczego. Najczęściej brakuje pola `text` albo `label` w danych. Dodaj brakujące pola i sprawdź ponownie.
4. **Problem 4: quantize kończy się statusem SKIPPED.** Rozwiązanie: to nie błąd. Na komputerze brakuje biblioteki `torchao`. W katalogu wyjściowym jest plik `QUANTIZE_TEMPLATE.md` z instrukcją, jak to zrobić ręcznie.
5. **Problem 5: komenda zwraca `No module named`.** Rozwiązanie: python nie widzi paczki mltk, bo nie aktywowałeś środowiska z kroku 0. Uruchom `source .venv/bin/activate` albo użyj pełnej ścieżki `.venv/bin/mltk doctor`. Gdy komenda doctor już działa, dopiero wtedy jej raport powie, czego jeszcze brakuje.

## Ściąga: wszystkie komendy

| Komenda | Co robi w jednym zdaniu |
| --- | --- |
| `doctor` | Sprawdza komputer i biblioteki. |
| `dataset-eval` | Sprawdza dane przed treningiem. |
| `select` | Podpowiada metodę treningu. |
| `plan` | Liczy budżet czasu i zasobów. |
| `train` | Trenuje mały model. |
| `run` | Uruchamia adapter pod nadzorem. |
| `resume-test` | Testuje przerwanie i wznowienie treningu. |
| `eval` | Ocenia bieg po treningu. |
| `export` | Wynosi model bez lock-inu. |
| `loop` | Prowadzi pętlę eksperymentów z decyzją KEEP czy REVERT. |
| `hpo` | Szuka najlepszych hiperparametrów. |
| `decontaminate` | Wykrywa wyciek pytań eval do treningu. |
| `synthesize` | Tworzy dane syntetyczne offline. |
| `quantize` | Zmniejsza model z kontrolą regresji. |
| `launch` | Przygotowuje plan uruchomienia w chmurze. |
| `status` | Przegląda twoje treningi w katalogu runs. |
| `catalog` | Pokazuje listę metod treningu. |
| `adapters` | Pokazuje listę adapterów. |
| `frameworks` | Pokazuje katalog frameworków OSS. |
| `matrix` | Pokazuje macierz metod i poziomów zaufania. |
| `secret-scan` | Szuka sekretów w repo. |
| `eject` | Eksportuje czysty projekt bez zależności od mltk. |
| `e2e` | Prowadzi pełny przykład end-to-end na CPU. |

Każda komenda przyjmuje flagę `--json`, którą warto dodać, gdy wynik ma trafić do skryptu.

## Mini-słowniczek

**checkpoint:** zapis stanu treningu, od którego da się wznowić.
**LoRA:** tani sposób douczania dużych modeli, trenuje tylko małą część wag.
**adapter:** wtyczka łącząca mltk z zewnętrznym frameworkiem.
**baseline:** punkt odniesienia, wynik przed ulepszaniem.
**bramka:** automatyczny test, który musi przejść zanim coś ruszy.
**overfitting:** model zapamiętał dane treningowe zamiast się ich nauczyć.
**duplikat bliski:** dwie niemal identyczne próbki danych, które psują ocenę.
**wyciek danych:** pytanie z testu trafiło do treningu, wynik jest zawyżony.
**kwantyzacja:** zmniejszenie modelu przez mniej dokładne liczby, np. int8.
**fingerprint:** unikalny skrót pliku, służy do sprawdzenia, że dane się nie zmieniły.

## Gdzie szukać dalej

- [docs/glossary.md](docs/glossary.md): pełny słownik 39 pojęć.
- [docs/architecture-training-os.md](docs/architecture-training-os.md): jak repozytorium jest zbudowane w środku.
- [examples/README.md](examples/README.md): gotowe scenariusze do skopiowania.
