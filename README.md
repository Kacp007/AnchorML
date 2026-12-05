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
trafienie wygrywa): flaga `--network` (CLI, oba skrypty matryc) lub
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
| `sepolia` | 11155111 | L1 (Ethereum PoS) | https://sepolia.etherscan.io |
| `baseSepolia` | 84532 | L2 (OP Stack, rozliczana na Sepolii) | https://sepolia.basescan.org |

Pełny opis (klucze, faucety, deploy, matryce, nazewnictwo plików):
[`docs/TESTNET.md`](docs/TESTNET.md).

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

`scripts/run_tx_matrix.py` wysyła `registerModel` i `storeRecord`, każdą
operację 50 razy (domyślnie), po jednej transakcji rozgrzewkowej, która nie
wchodzi do statystyk. Transakcje idą sekwencyjnie: każda czeka na włączenie
do bloku przed następną. Finalność śledzi osobny wątek, który odpytuje tagi
`safe` i `finalized`, więc cały przebieg na Sepolii trwa mniej więcej czas
wysyłki plus jedno okno finalności (~15 min), a nie 100 × 15 min. Bez
`--network` skrypt używa sieci rozwiązanej jak wszędzie indziej.
`scripts/run_testnet_matrix.py` to przestarzały alias.

```powershell
python scripts/run_tx_matrix.py --network sepolia --dry-run
python scripts/run_tx_matrix.py --network sepolia `
    --network-nodes <N> --network-nodes-source "<źródło, data>"
python scripts/run_tx_matrix.py --network baseSepolia `
    --network-nodes 1 --network-nodes-source "single sequencer"
python scripts/run_tx_matrix.py --network localhost -n 3 --yes   # test lokalny
python scripts/run_training_matrix.py --network sepolia --sklearn-only
```

Wyniki trafiają do `benchmark-results/<sieć>/` (UTF-8 z BOM, czytelne
w Excelu), a każda nazwa pliku zaczyna się od nazwy sieci:

- `<sieć>_tx_matrix_<run>_raw.csv`: wiersz na transakcję (gaz, cena, koszt
  z opłatą L1 na L2, nonce, blok, `inclusion_ms`, `safe_ms`, `finality_ms`,
  wykrycie reorgu);
- `<sieć>_tx_matrix_<run>_summary.csv`: wiersz na parę (operacja, metryka),
  z kolumnami n, średnia, SD (próbkowe), `mean_pm_sd` („średnia ± SD”),
  mediana, P95 (interpolacja liniowa), min i max, `safe_source`, oraz opisem
  sieci (wersja klienta, peery węzła RPC, liczba węzłów sieci ze źródłem,
  średni czas bloku, opóźnienie `finalized`, warstwa, semantyka finalności);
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
  z `finalized`, co odnotowuje kolumna `safe_source`.
- Liczby węzłów całej sieci nie da się pobrać przez JSON-RPC, dlatego podaje
  się ją flagą `--network-nodes` razem ze źródłem. `rpc_peer_count` to liczba
  peerów samego węzła RPC; hostowani providerzy często jej nie udostępniają.
- Na lokalnym Anvilu finalność jest równa włączeniu do bloku, bo nie ma tam
  konsensusu.

## Testy

```powershell
npm test
python -m unittest discover -s backend/tests
python -m compileall backend frontend scripts
```

## Licencja

MIT
