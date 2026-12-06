L'utente chiede una panoramica. Metto un titolo, un elenco, un po' di codice e una tabella, così si vede come la chat rende ogni pezzo.</think>

## Una risposta con un po' di tutto

Questa è una risposta **finta**: la scrive il motore di prova, senza modello e senza GPU. Serve a vedere come la chat mostra il testo, con *corsivo*, **grassetto**, `codice in linea` e un [collegamento](https://github.com/Rccrd12/mantissa).

### Un elenco

1. Primo punto, breve.
2. Secondo punto, un po' più lungo, per vedere come va a capo quando la riga non ci sta più nella colonna della chat.
3. Terzo punto, con un sotto-elenco:
   - una voce
   - un'altra voce

### Del codice

```python
def saluta(nome: str) -> str:
    """Un saluto, per provare l'evidenziazione."""
    return f"Ciao, {nome}!"

print(saluta("Mantissa"))
```

### Una tabella

| Motore | Velocità | Note |
|---|---:|---|
| Prova | 60 tok/s | nessuna GPU |
| Vero | dipende | il modello sulla scheda |

> Una citazione, per vedere il blocco rientrato.

E una formula: $e^{i\pi} + 1 = 0$.
