Lo schema va disegnato, anche con le parentesi senza virgolette che un modello piccolo dimentica.
</think>

Ecco come una domanda diventa una risposta:

```mermaid
flowchart TD
    A[Domanda (testo o foto)] --> B{Serve cercare?}
    B -->|Sì (web)| C[Cerca e legge le pagine]
    B -->|No| D[Pensa]
    C --> D
    D --> E([Risposta])
```

E chi parla con chi:

```mermaid
sequenceDiagram
    participant P as Pagina
    participant S as Server
    P->>S: domanda
    S-->>P: risposta, una parola alla volta
```

Il codice resta a un clic di distanza.
