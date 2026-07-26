# AI Audit System

Lokalny demonstrator audytu modeli AI połączony z blockchainem Ethereum.
System umożliwia trening i rejestrację modeli, wykonywanie inferencji,
weryfikację integralności oraz zapisywanie wyników audytów na niezmiennym
rejestrze EVM.

## Założenia

- blockchain przechowuje hashe, adres wykonawcy, timestamp i podstawowe metadane;
- modele, datasety i pełne manifesty provenance pozostają poza blockchainem;
- integralność jest sprawdzana przez ponowne obliczenie SHA-256;
- MetaMask uwierzytelnia użytkownika podpisem EIP-4361 i podpisuje transakcje;
- użytkownik ma dostęp tylko do odczytu, audytor może wykonywać operacje zapisu,
  a administrator zarządza rolą audytora;
- projekt wykorzystuje lokalny Anvil i publiczne konta testowe — nie jest
  przeznaczony do wdrożenia produkcyjnego.

## Architektura

```mermaid
flowchart LR
    UI["Streamlit UI"] --> APP["Python backend"]
    APP --> AI["Hugging Face / sklearn / OpenAI"]
    APP --> HASH["SHA-256 + provenance"]
    APP --> WEB3["Web3.py"]
    UI --> MM["MetaMask"]
    MM --> CONTRACTS["Solidity contracts"]
    WEB3 --> CONTRACTS
    CONTRACTS --> ANVIL["Anvil EVM"]
```

Najważniejsze komponenty:

- `frontend/` — interfejs Streamlit, MetaMask i nawigacja zależna od roli;
- `backend/training/` — trening sklearn i fine-tuning Hugging Face;
- `backend/inference/` — inferencja lokalna, Hugging Face i OpenAI;
- `backend/provenance/` — manifesty oraz deterministyczne hashowanie;
- `backend/core/blockchain.py` — odczyty i budowanie transakcji Web3.py;
- `contracts/AccessRegistry.sol` — role administratora i audytora;
- `contracts/AIModelRegistry.sol` — rejestr modeli i provenance;
- `contracts/InferenceStore.sol` — hashe wejścia i odpowiedzi;
- `contracts/ModelAudit.sol` — automatyczne rekordy operacji audytowych;
- `scripts/deploy.js` — wdrożenie kontraktów;
- `docker-compose.yml` — trwały lokalny node Anvil.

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
4. zapisuje ich adresy w `.env`;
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
2. użyj **Add / switch to AI Audit Anvil**;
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

## Testy

```powershell
npm test
python -m compileall backend frontend
```

## Licencja

MIT
