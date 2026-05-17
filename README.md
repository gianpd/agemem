# Prova Tecnica — Tuurbo.ai

**Gara tecnica** per lo sviluppo di un Cloudflare Worker che opera come reverse proxy intelligente davanti a siti web statici, ottimizzando la delivery dei contenuti per crawler AI, SEO automatico con LLM e pre-rendering server-side.

---

## Panoramica

La prova consiste nel costruire, in **5 ore**, tre livelli progressivi di funzionalità su un Cloudflare Worker posizionato davanti a uno dei seguenti siti (assegnato all'inizio):

| Sito                      | URL                              |
|---------------------------|----------------------------------|
| Tuurbo Blog               | https://www.tuurbo-blog.com      |
| Tuurbo E-Commerce         | https://www.tuurbo-ecommerce.com |
| Tuurbo Trainer            | https://www.tuurbo-trainer.com   |

**Vincolo fondamentale:** il sito non è modificabile — nessun accesso al repo, nessuna modifica ai file. Ogni funzionalità passa esclusivamente dal Worker Cloudflare.

I livelli sono progressivi e valutati indipendentemente: ci si può fermare dove si arriva.

---

## Architettura Generale

```
Client (Browser / Crawler)
         │
         ▼
   Cloudflare Worker
   ┌─────────────────────────────┐
   │  Livello 1: Markdown per AI │
   │  Livello 2: SEO via LLM     │
   │  Livello 3: Pre-rendering   │
   └─────────────────────────────┘
         │
         ▼
     Sito Originale (statico, immutabile)
```

### Servizi esterni utilizzati

| Servizio     | Ruolo                                          |
|-------------|------------------------------------------------|
| **Cloudflare Workers** | Infrastruttura di esecuzione server-side     |
| **OpenAI / Claude**    | LLM per generazione SEO e contenuti          |
| **DataForSEO**         | Dati SERP (keyword, intent, volume, CPC, etc.) |

### Credenziali (fornite all'inizio della prova)

- **Cloudflare:** invito via email all'account
- **Claude:** API key `sk-ant-api03-...`
- **OpenAI:** API key `sk-proj-...`
- **DataForSEO:** email `tools@tuurbo.ai` / password `d16fcff96a4461d4`

---

## Livello 1 — Versione per Modelli AI

### Obiettivo

Quando un crawler AI (ChatGPT, Perplexity, Claude, etc.) visita una qualsiasi pagina del sito, il Worker intercetta la richiesta e restituisce una versione **markdown** pulita e strutturata, ottimizzata per il consumo da parte di un LLM.

### Comportamento

1. **Classificazione del client:** il Worker analizza lo `User-Agent` e altri header della request per determinare se il visitatore è un crawler AI.
2. **Trasformazione:** se crawler AI → il contenuto HTML viene convertito in markdown:
   - Solo testo rilevante: titolo, paragrafi, liste, link
   - Scartati: navigazione, footer, cookie banner, elementi decorativi
   - Link e immagini convertiti in sintassi markdown, preservando testo e attributi `alt`
3. **Blocco metadati** in testa al markdown prodotto:

```markdown
# {Titolo della pagina}
url: {url canonico}
description: {descrizione}
keyword: {keyword target}
last-modified: {data}
---

{Contenuto in markdown}
```

### Rotta di test

Esporre una rotta alternativa per testare il risultato senza simulare un crawler:
- `{path}/llms`
- `?debug=llm`

### Criteri di valutazione

- Coerenza della **logica di classificazione** (esplicita, prioritizzata, documentata nei commenti)
- Non esiste una risposta unica: conta il ragionamento, non la lista di user-agent.

---

## Livello 2 — SEO Tecnico con AI

### Obiettivo

Generare automaticamente tag SEO mancanti usando un LLM e iniettarli in ogni risposta HTML, senza toccare il repository del sito.

### Flusso

```
HTTP Request
    │
    ▼
Recupero dati SERP da DataForSEO (keyword, intent, volume, CPC, competitor, SERP features)
    │
    ▼
Costruzione prompt condizionale per LLM
    │
    ▼
Chiamata LLM → generazione tag SEO
    │
    ▼
Iniezione nella risposta HTML
```

### Tag iniettati

| Tag                                    | Note                                    |
|----------------------------------------|-----------------------------------------|
| `<title>`                              | Con regole SEO condizionali             |
| `<meta name="description">`            | Con regole SEO condizionali             |
| `og:title`, `og:description`, `og:url`, `og:type` | Open Graph                        |
| `<link rel="canonical">`               | URL canonico corretto                   |
| JSON-LD structured data                | `WebSite` + `SearchAction` in homepage; `BreadcrumbList` nelle pagine interne |

### Regole condizionali (implementate nel codice, NON nel prompt)

Le regole sono valutate **nell'ordine**:

#### Regola 1 — Intento di ricerca
| Intento        | Regola title                                      |
|----------------|---------------------------------------------------|
| `informational`| Inizia con domanda o "Come", "Cosa", "Perché"     |
| `transactional`| Contiene verbo d'azione: "Scopri", "Prova", "Ottieni" |
| `navigational` | Il brand compare in prima posizione               |

#### Regola 2 — CPC
| CPC        | Regola description                                   |
|------------|------------------------------------------------------|
| > €2       | **Non** usare le stesse parole dei primi 3 risultati SERP nei primi 10 token |
| ≤ €2       | Nessun vincolo di differenziazione                    |

#### Regola 3 — SERP Features
| Feature            | Regola                                                            |
|--------------------|-------------------------------------------------------------------|
| Featured snippet   | Title formulato come risposta diretta a una domanda               |
| Knowledge panel    | JSON-LD include campi aggiuntivi: founder, foundingDate, description |
| Nessuna feature    | Nessun vincolo aggiuntivo                                         |

#### Regola 4 — Volume
| Volume          | Regola title                                       |
|-----------------|----------------------------------------------------|
| > 1.000/mese    | Keyword principale entro i primi 30 caratteri      |
| ≤ 1.000/mese    | Priorità alla leggibilità, posizione keyword flessibile |

### Vincoli architetturali

- **Storage:** i risultati LLM vanno messi in cache/storage. Chiamare l'LLM a ogni richiesta HTTP è un errore.
- **Fallback:** se DataForSEO non risponde, l'LLM va in errore, o si supera una soglia di latenza → servire comunque la pagina con valori di fallback.
- **Verificabilità:** due pagine con intenti diversi devono produrre prompt — e output — diversi.

---

## Livello 3 — Pre-rendering per Crawler

### Obiettivo

Garantire che i crawler (motori di ricerca e AI) ricevano una versione **completa** della pagina con tutto il contenuto JavaScript già risolto e presente come **HTML statico**, senza che gli utenti normali subiscano rallentamenti.

### Flusso

| Tipo di richiesta | Comportamento                                                    |
|-------------------|------------------------------------------------------------------|
| **Utente normale** | La richiesta passa **invariata**, senza latenza aggiuntiva       |
| **Crawler**        | La richiesta viene intercettata: il Worker restituisce una versione pre-renderizzata con JS già eseguito lato server |

### Vincoli

1. Il risultato del pre-rendering va in **storage**: richieste crawler successive non devono rieseguire il processo.
2. **Fallback:** se il processo fallisce o supera il timeout → servire la pagina originale. Meglio una risposta parziale che nessuna risposta.
3. La scelta implementativa (es. utilizzo di funzionalità server-side JS di Cloudflare) va **motivata nei commenti del codice**.

---

## Documentazione Richiesta

- **Niente documenti separati.**
- Commentare il codice dove le scelte non sono ovvie, in particolare:
  - Logica di classificazione crawler AI (Livello 1)
  - Regole di costruzione del prompt LLM (Livello 2)
- Lasciare un **README breve** (questo file) con:
  - Istruzioni di deploy
  - Descrizione di cosa fa ogni Worker

---

## Assegnazione Sito e Inizio Prova

All'inizio della prova verrà comunicato il sito su cui lavorare tra i tre disponibili. La prova ha una durata complessiva di **5 ore**.

---

## Deployment

1. Accettare l'invito Cloudflare ricevuto via email
2. Configurare il Worker nel dashboard Cloudflare
3. Puntare il Worker sul dominio assegnato come reverse proxy
4. Verificare il funzionamento tramite la rotta `?debug=llm` (Livello 1)
5. Monitorare i log per validare i tre livelli
