# AI Audit System

Prototyp systemu audytu modeli AI połączony z blockchainem Ethereum.
System umożliwia trening i rejestrację modeli, wykonywanie inferencji,
weryfikację integralności oraz zapisywanie wyników audytów na niezmiennym
rejestrze EVM.

## Wymagania

- Windows PowerShell;
- Node.js 22 lub nowszy;
- Python 3.10 lub nowszy;
- Docker Desktop z Docker Compose;
- rozszerzenie MetaMask;
- opcjonalnie karta NVIDIA dla treningu CUDA.

## Instalacja

```powershell
git clone <adres-repozytorium>
cd AI-Audit-repo

npm install

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Wariant CPU:
pip install -r backend\requirements-cpu.txt

# Alternatywnie wariant NVIDIA CUDA:
# pip install -r backend\requirements-gpu.txt

Copy-Item .env.example .env
```

Opcjonalne integracje wymagają ustawienia w `.env`:

```dotenv
HUGGINGFACE_TOKEN=
HF_HUB_USER=
OPENAI_API_KEY=
```

## Uruchomienie

Najpierw uruchom Docker Desktop, a następnie:

```powershell
.\start.ps1
```

Skrypt:

1. kompiluje i testuje kontrakty;
2. uruchamia Anvil na `http://127.0.0.1:8545`;
3. wdraża lub wykorzystuje istniejące kontrakty;
4. zapisuje ich adresy w `deployments/localhost.json` (oraz w `.env`);
5. uruchamia Streamlit na `http://localhost:8501`.

Ręczne uruchomienie:

```powershell
npm run compile
npm test
docker compose up -d anvil
npx hardhat run scripts/deploy.js --network localhost
streamlit run frontend/app.py
```

Stan blockchaina jest przechowywany w wolumenie Dockera. Pełne wyczyszczenie
lokalnego chaina:

```powershell
docker compose down -v
```

## MetaMask

Po otwarciu aplikacji:

1. kliknij **Connect MetaMask**;
2. użyj **Switch to AI Audit Anvil** (na testnecie: **Switch to Sepolia**);
3. podpisz komunikat logowania;
4. zatwierdzaj transakcje zapisu w MetaMask.

Parametry sieci:

- RPC URL: `http://127.0.0.1:8545`;
- Chain ID: `1337`;
- symbol: `ETH`.

Publiczne konta demonstracyjne:

| Rola | Adres | Klucz prywatny |
|---|---|---|
| Admin | `0xf39Fd6e51aad88F6F4ce6aB8827279cffFb92266` | `ac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80` |
| Auditor | `0x70997970C51812dc3A010C7d01b50e0d17dc79C8` | `59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d` |
| User | `0x3C44CdDdB6a900fa2b585dd299e03d12FA4293BC` | `5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a` |

Klucze są publiczne i służą wyłącznie do lokalnych testów. Nie wolno używać
ich w publicznych sieciach ani przesyłać na nie prawdziwych środków.

## Publiczny testnet (Sepolia L1, Base Sepolia L2)

Lokalny Anvil i testnety działają obok siebie. Sieć wybiera (pierwsze
trafienie wygrywa): flaga `--network` (CLI, skrypty pomiarowe) lub
`-Network` (`start.ps1`), zmienna `AI_AUDIT_NETWORK` w środowisku procesu,
ta sama zmienna w `.env`, a na końcu domyślnie `localhost`. Definicje sieci
(chain id, warstwa, explorer, publiczny RPC dla MetaMask, finalność) są
w jednym pliku `networks.json`, wspólnym dla Hardhata, skryptu deploy,
`start.ps1` i backendu. Każda sieć ma własne adresy kontraktów
(`deployments/<sieć>.json`), własne katalogi stanu (`models/<sieć>/`,
`manifests/<sieć>/`, `training-params/<sieć>/`) i własne wyniki
(`benchmark-results/<sieć>/`), więc dane z różnych łańcuchów się nie mieszają.

| Sieć | Chain ID | Warstwa | Explorer |
|---|---|---|---|
| `localhost` | 1337 | Anvil (Docker) | brak |
| `bench` | 31337 | Anvil pomiarowy (Docker, bez zapisu stanu) | brak |
| `sepolia` | 11155111 | L1 (Ethereum PoS) | https://sepolia.etherscan.io |
| `baseSepolia` | 84532 | L2 (OP Stack, rozliczana na Sepolii) | https://sepolia.basescan.org |

### Konfiguracja

1. Wygeneruj **nowy** klucz tylko do testnetu i zasil go z faucetu Sepolia
   (dla Base Sepolia przenieś ETH oficjalnym bridge'em albo użyj faucetu Base).
   Backend odmawia podpisywania na sieci publicznej każdym z 20 znanych kont
   Anvila/Hardhata (sprawdzany jest adres), bo boty natychmiast przejmują
   środki wysłane na te adresy.
2. W `.env` uzupełnij:

```dotenv
SEPOLIA_RPC_URL=https://...        # np. Alchemy/Infura; klucz API zostaje po stronie serwera
BASE_SEPOLIA_RPC_URL=https://...
TESTNET_PRIVATE_KEY=0x...
INITIAL_AUDITOR=                    # opcjonalnie adres MetaMask z AUDITOR_ROLE
```

   Hardhat wczytuje `.env` sam. Klucz można też trzymać w keystore:
   `npx hardhat keystore set TESTNET_PRIVATE_KEY`.

3. Wdróż kontrakty i uruchom aplikację:

```powershell
npm run deploy:sepolia               # albo: npm run deploy:base-sepolia
.\start.ps1 -Network sepolia -SkipTests
```

Skrypt deploy sprawdza chain id RPC względem `networks.json` i przerywa, jeśli
saldo jest niższe od szacowanego kosztu wdrożenia. `start.ps1 -Network` ustawia
sieć tylko na czas swojego działania i przywraca poprzednią wartość
`AI_AUDIT_NETWORK` w powłoce.

Na sieci publicznej każdy zapis podpisuje MetaMask zalogowanego portfela;
podpisywanie kluczem operatora po stronie serwera działa tylko lokalnie.
MetaMask zna Sepolię natywnie, więc aplikacja wywołuje tylko
`wallet_switchEthereumChain`. Base Sepolia jest dodawana z publicznym RPC
z profilu, a nigdy z `SEPOLIA_RPC_URL`, który może zawierać klucz API.

### Matryca transakcji

`scripts/run_tx_matrix.py` (scenariusz XII, `tx_matrix`, zob. [Scenariusze
pomiarowe](#scenariusze-pomiarowe)) wysyła `registerModel` i `storeRecord`,
każdą operację 50 razy (domyślnie), po jednej transakcji rozgrzewkowej, która
nie wchodzi do statystyk. W każdym powtórzeniu kolejność operacji jest losowana
z seeda zapisanego w CSV (`--seed` ją odtwarza). Transakcje idą sekwencyjnie:
każda czeka na włączenie do bloku przed następną. Finalność śledzi osobny
wątek, który odpytuje tagi `safe` i `finalized`, więc cały przebieg na Sepolii
trwa mniej więcej czas wysyłki plus jedno okno finalności (~15 min), a nie
100 × 15 min. Bez
`--network` skrypt używa sieci rozwiązanej jak wszędzie indziej.
`scripts/run_testnet_matrix.py` to przestarzały alias.

```powershell
python scripts/run_tx_matrix.py --network sepolia --dry-run
python scripts/run_tx_matrix.py --network sepolia `
    --network-nodes <N> --network-nodes-source "<źródło, data>"
python scripts/run_tx_matrix.py --network baseSepolia `
    --network-nodes 1 --network-nodes-source "single sequencer"
python scripts/run_tx_matrix.py --network bench -n 3 --yes       # test lokalny
python scripts/run_training_matrix.py --network sepolia --sklearn-only
```

Wyniki trafiają do `benchmark-results/<sieć>/` (UTF-8 z BOM, czytelne
w Excelu), a każda nazwa pliku zaczyna się od nazwy sieci:

- `<sieć>_tx_matrix_<run>_raw.csv`: wiersz na transakcję (gaz, cena, koszt
  z opłatą L1 na L2, nonce, blok, `inclusion_ms`, `safe_ms`, `finality_ms`,
  wykrycie reorgu);
- `<sieć>_tx_matrix_<run>_summary.csv`: wiersz na parę (operacja w kolumnie
  `param`, metryka) we wspólnym schemacie podsumowań scenariuszy: n, średnia,
  SD (próbkowe), `mean_pm_sd` („średnia ± SD”), mediana, P95 (interpolacja
  liniowa), min i max, `note` (źródło czasu `safe`), seed oraz opis sieci
  (wersja klienta, peery węzła RPC, liczba węzłów sieci ze źródłem, średni czas
  bloku, opóźnienie `finalized`, warstwa, semantyka finalności);
- `<sieć>_tx_matrix.csv`: podsumowania wszystkich kompletnych przebiegów na
  tej sieci. Przebiegi niekompletne (przerwane błędem albo z transakcjami,
  które nie osiągnęły `finalized` w limicie czasu) nie są dopisywane; ich
  podsumowanie ma powód w kolumnie `incomplete`;
- `<sieć>_training_matrix_<run>.csv` i `<sieć>_training_matrix.csv`: wyniki
  matrycy treningowej z jednego przebiegu i zbiorczo (tylko udane wiersze).

Uwagi metodologiczne:

- `inclusion_ms` to czas od zwrotu `eth_sendRawTransaction` do zobaczenia
  receiptu, z rozdzielczością równą interwałowi odpytywania (0,25 s na
  Sepolii, 0,05 s na Base). `inclusion_block_s` to zgrubna wartość
  z timestampu bloku (rozdzielczość 1 s).
- `finality_ms` ma rozdzielczość interwału odpytywania tagów (4 s). Na L2
  `finalized` oznacza, że batch z blokiem jest sfinalizowany na L1. Gdy
  provider nie obsługuje tagu `safe`, `safe_ms` jest wyprowadzane
  z `finalized`, co odnotowuje kolumna `safe_source` (w podsumowaniu `note`).
- Liczby węzłów całej sieci nie da się pobrać przez JSON-RPC, dlatego podaje
  się ją flagą `--network-nodes` razem ze źródłem. `rpc_peer_count` to liczba
  peerów samego węzła RPC; hostowani providerzy często jej nie udostępniają.
- Na lokalnym Anvilu finalność jest równa włączeniu do bloku, bo nie ma tam
  konsensusu.

## Scenariusze pomiarowe

Pomiary kosztu audytu uruchamia `scripts/run_scenarios.py`. Scenariusz
deklaruje komórki (parametr i rozmiar `k`) oraz liczbę powtórzeń, a wspólny
mechanizm pomiarowy (`backend/scenarios/`) robi resztę: rozgrzewkę, kolejność
komórek losowaną w każdym powtórzeniu z zapisanego seeda, śledzenie
finalności, statystyki i pliki CSV w jednym schemacie.

| | Klucz | Co mierzy | Domyślnie |
|---|---|---|---|
| XI | `sequential` | serie k zapisów `storeRecord` ścieżką aplikacji, jeden po drugim | k = 1, 10, 100, 1000; 10 powtórzeń |
| XII | `tx_matrix` | `registerModel` i `storeRecord`: gaz, włączenie do bloku, `safe`, `finalized` | 50 powtórzeń |
| XIII | `batched` | k rekordów pod jednym korzeniem Merkle: gaz korzenia i na rekord, budowa drzewa, dowody i ich weryfikacja | k = 1, 10, 100, 1000; 30 powtórzeń |
| XIV | `overhead` | narzut audytu jednej inferencji: warianty V0–V3 i ich różnice w obrębie powtórzenia | 30 powtórzeń, osobny przebieg dla każdego artefaktu |

### Węzeł pomiarowy `bench`

Lokalne pomiary idą na osobny, ulotny węzeł Anvil (`bench`: chain id 31337,
port 8546). Nie zapisuje on stanu na dysk i nie ma wolumenu, więc pomiary nie
mieszają się z danymi aplikacji na `localhost` i nie obejmują narzutu zrzutów
stanu. Stan znika razem z zatrzymaniem kontenera, dlatego po każdym starcie
trzeba ponownie wdrożyć kontrakty:

```powershell
npm run compile
docker compose up -d anvil-bench
npx hardhat run scripts/deploy.js --network bench
```

Każdy scenariusz najlepiej uruchamiać na świeżym łańcuchu (zob. uwagi
metodologiczne). Restart kontenera czyści łańcuch, a potem trzeba ponownie
wdrożyć kontrakty:

```powershell
docker compose restart anvil-bench
npx hardhat run scripts/deploy.js --network bench
```

Po pomiarach: `docker compose stop anvil-bench`.

### Uruchomienie

```powershell
python scripts/run_scenarios.py --scenario sequential --network bench
python scripts/run_scenarios.py --scenario tx_matrix --network bench
python scripts/run_scenarios.py --scenario batched --network bench
python scripts/run_scenarios.py --scenario overhead --network bench
```

Na `bench` XI z ustawieniami domyślnymi (11 111 transakcji) trwa ok.
kwadransa, pozostałe po kilka minut lub krócej. Najważniejsze flagi:

- `--reps N`: liczba powtórzeń każdej komórki;
- `--k 1,10,100`: rozmiary serii lub partii (XI, XIII);
- `--seed S`: odtwarza kolejność komórek i dane syntetyczne przebiegu;
- `--dry-run`: preflight, opis sieci i szacunek kosztu bez wysyłania transakcji;
- `--yes`: bez pytania o potwierdzenie na sieci publicznej;
- `--model-id N`: odwołanie do istniejącego modelu zamiast rejestracji nowego;
- `--artifact ŚCIEŻKA` (XIV, można powtarzać): artefakt modelu względem
  katalogu repozytorium.

Pełną listę pokazuje `python scripts/run_scenarios.py --help`. XIV domyślnie
mierzy `models/matrix_logreg_s2000_v1.0.0.joblib` i
`models/matrix_distilbert_s400_v1.0.0`. Jeśli ich nie ma (modele trenowane
na danej sieci leżą w `models/<sieć>/`), wskaż artefakty flagą `--artifact`.

Na sieciach publicznych (XII i XIII) skrypt pokazuje szacunek kosztu i pyta
o potwierdzenie. XIII z ustawieniami domyślnymi to 122 transakcje (120
korzeni, rozgrzewka i rejestracja modelu), a na sieci publicznej weryfikuje
on-chain najwyżej 10 dowodów na partię, zawsze z najgłębszym liściem.

### Wyniki

Pliki trafiają do `benchmark-results/<sieć>/` (UTF-8 z BOM):

- `<sieć>_<scenariusz>_<run>_raw.csv`: wiersz na jednostkę (transakcję, a w
  XIV wykonanie wariantu); rozgrzewka jest oznaczona w kolumnie `warmup`;
- `<sieć>_<scenariusz>_<run>_repetitions.csv`: wiersz na (komórkę,
  powtórzenie) z metrykami powtórzenia, pozycją komórki w kolejności
  (`position`) i polami opisowymi, np. `batch_id` w XIII albo
  `variant_order` w XIV;
- `<sieć>_<scenariusz>_<run>_summary.csv`: wiersz na (komórkę, metrykę);
- `<sieć>_<scenariusz>.csv`: podsumowania wszystkich kompletnych przebiegów.

Kolumny podsumowania:

- `subject`, `param`, `k`: komórka, np. artefakt w XIV, operacja i rozmiar;
- `level`: `repetition`, gdy jedna wartość przypada na powtórzenie (np. czas
  na rekord całej serii), albo `unit`, gdy jedna wartość przypada na jednostkę
  (np. transakcję);
- `metric`, `unit`, `n`, `mean`, `sd`, `mean_pm_sd`, `median`, `p95`, `min`,
  `max`: statystyki;
- `note`: dodatkowe informacje, np. źródło czasu `safe`;
- opis sieci;
- `repetitions`, `warmup`, `seed`, `started_at`, `finished_at`;
- `incomplete`: powód, gdy przebieg przerwano (każdy błąd, w tym odrzucony
  dowód w XIII) albo gdy nie wszystkie transakcje osiągnęły finalność. Takie
  przebiegi zapisują się w całości, ale nie trafiają do pliku zbiorczego.

### Uwagi metodologiczne

- Zapisy pojedyncze (XI, XII) idą sekwencyjnie: każda transakcja czeka na
  receipt przed następną. To zaniża przepustowość kotwiczenia pojedynczego
  (bez równoległych nonce'ów), więc czasy trzeba czytać z tym zastrzeżeniem.
- XI mierzy ścieżkę zapisu aplikacji (`store_inference`): `sign_ms` obejmuje
  też zapytania RPC przed wysłaniem (szacowanie gazu, nonce, opłaty).
- Na Anvilu czas do włączenia transakcji do bloku rośnie z liczbą rekordów
  zapisanych już na węźle. W przebiegu XI wzrósł z ok. 14 ms na pustym węźle
  do ok. 88 ms po 11 tys. rekordów, czyli ok. 7 ms na każde 1000 rekordów. To
  cecha węzła deweloperskiego, nie aplikacji. Losowa kolejność komórek rozkłada
  ten dryf równo na wszystkie k, ale bezwzględne czasy zależą od stanu węzła.
  Dlatego każdy scenariusz warto uruchamiać na świeżym łańcuchu, a czasy XI,
  który sam zapisuje 11 111 rekordów, czytać z tym zastrzeżeniem.
- Na `bench` rozdzielczość `inclusion_ms` i `mined_ms` to jeden cykl
  odpytywania o receipt: 0,01 s plus jedno zapytanie RPC, razem ok. 12 ms.
- Czas rekordu w partii (XIII) nie obejmuje czekania na zapełnienie partii,
  ok. (k − 1) / (2λ) przy λ rekordach na sekundę, bo zależy ono od ruchu.
- XIII: `verify_gas` to `eth_estimateGas` samodzielnego wywołania
  `verifyBatchRecord` dla najgłębszego liścia, razem z 21 000 gazu bazowego
  i calldata. Pierwszy korzeń na świeżym kontrakcie kosztuje więcej (zimne
  sloty pamięci); pokrywa to rozgrzewka.
- XIV: V0 obejmuje wczytanie modelu z dysku, które backendy sklearn i
  klasyfikatora Hugging Face wykonują przy każdym wywołaniu. Kroki są też
  mierzone bezpośrednio (`hash_ms`, `store_ms`, `audit_ms`, poziom `unit`),
  bo różnica dwóch czasów inferencji nie rozróżnia mikrosekund hashowania.
- Ceny gazu na testnetach nie są reprezentatywne. Przenoszalne są jednostki
  gazu, `l1_fee_wei` i `calldata_bytes`.

### Partie Merkle i `verify-proof`

`InferenceStore.storeBatchRoot(root, count, modelId)` zapisuje korzeń partii
k rekordów jednego modelu jedną transakcją. Drzewo jest zgodne
z `StandardMerkleTree` z OpenZeppelin: liść to podwójny keccak256
z `abi.encode(modelId, index, inputHash, outputHash)`, węzły hashują
posortowane pary. Liście partii zapisuje plik
`batches/<sieć>/batch_<id>.json` (same hashe, bez treści zapytań). Bez niego
nie da się dowieść przynależności rekordu, bo łańcuch przechowuje tylko
korzeń. Partie tworzy obecnie scenariusz XIII.

Weryfikacja jednego rekordu partii w aplikacji i przez widok kontraktu
`verifyBatchRecord`, np. pierwszego rekordu pierwszej mierzonej partii po
przebiegu XIII na `bench` (partia 1 to rozgrzewka):

```powershell
$leaf = (Get-Content batches\bench\batch_2.json | ConvertFrom-Json).leaves[0]
python backend/cli.py --network bench verify-proof --batch-id 2 --index 0 `
    --input-hash $leaf.input_hash --output-hash $leaf.output_hash
```

Zamiast hashy można podać oryginalne teksty: `-i`/`--input-text` i
`-o`/`--output-text`. Komenda kończy się kodem 0 tylko wtedy, gdy obie
weryfikacje przechodzą.

### Ponowne wdrożenie istniejących sieci

`InferenceStore` ma nowe funkcje partii, więc wdrożenia sprzed tej zmiany
(`localhost`, Sepolia, Base Sepolia) trzeba wymienić. Skrypt deploy rozpoznaje
stary `InferenceStore` (brak `batchCount()`) i przy najbliższym uruchomieniu,
także przez `.\start.ps1`, wdraża od nowa wszystkie cztery kontrakty.
`FORCE_DEPLOY=1` wymusza nowe wdrożenie zawsze:

```powershell
$env:FORCE_DEPLOY = "1"; npx hardhat run scripts/deploy.js --network localhost; Remove-Item Env:FORCE_DEPLOY
npm run deploy:sepolia
npm run deploy:base-sepolia
```

Nowe kontrakty mają puste rejestry. Dotychczasowe modele, rekordy inferencji
i audyty zostają pod starymi adresami, a lokalne `models/`, `manifests/`
i `training-params/` wskazują ID modeli ze starego wdrożenia. Lokalnie
najczystsze wyjście to `docker compose down -v`, potem `.\start.ps1`
i ponowny trening modeli.

## Testy

```powershell
npm test
python -m unittest discover -s backend/tests
python -m compileall backend frontend scripts
```

## Licencja

MIT
