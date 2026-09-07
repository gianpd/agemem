# Recensione: Agemem Tenant Config per MVP Workflow

**Valutazione: 3/5**

**Use case**: Pipeline MVP in 6 stage (Problem Definition → ICP → Solution → Value Prop → GTM → MVP Definition), ogni stage con output JSON strutturato e web search.

**Cosa funziona**: L'isolamento tenant+org è solido — la memoria di un cliente non invade quella di un altro. Lo STM accumula contesto automaticamente tra gli stage, quindi ho eliminato 50 righe di codice che passavano `previous_outputs` a mano. La diagnostica (turn, stm_utilisation, tool_calls) è utile per debugging.

**Cosa delude**: 

1. **Nessun tool custom.** Il workflow MVP avrebbe bisogno di un tool "validate_json_output" che controlli lo schema prima di passare allo stage successivo. Impossibile senza modificare il core di Agemem.

2. **STM troppo stretto.** Con system prompt da 2500 token e 6 stage, lo spazio residuo è ~580 token/turno. `force_fit()` comprime, ma perde dettaglio. Ho dovuto accorciare i JSON degli stage per non far saltare il limite.

3. **Tutto sul LLM.** Non c'è validazione strutturale — se DeepSeek decide di omettere un campo JSON obbligatorio, il workflow prosegue con dati corrotti. Il system prompt è l'unico guardrail.

4. **Nessun workflow engine.** Gli stage avanzano solo perché dico "Execute stage: X" e spero che il LLM obbedisca. Niente state machine, niente branching, niente rollback.

**Verdetto**: Funziona per un MVP del MVP workflow. Ma se devi andare in produzione con 6 stage, JSON validato, e tool custom, preparati a scrivere codice nel core di Agemem — il `tenant.yaml` da solo non basta.
