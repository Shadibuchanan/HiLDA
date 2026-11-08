# Map refinement loop

This is the planned refinement step from the progress report's next steps. After each adaptation question, it
updates one document's map from the model's own trajectory. It never sees a gold answer. The Distiller and
Cartographer are prompts on the frozen model, and the Evictor is plain code.

## One update

```mermaid
flowchart TD
    A["Model answers a question on the document"] --> B["Distiller reads the trajectory"]
    B --> C{"Where was the answer?"}
    C -->|"In the first chunk opened"| D["Score that chunk up. No edits"]
    C -->|"Refocused to chunk X, or fell back and the answer text is in chunk X"| E["Score the first chunk down and chunk X up"]
    C -->|"Fell back and the answer text is in no chunk"| F["Score the first chunk down. No edits"]
    E --> G["Cartographer adds the question's name to chunk X and a shortcut to X in the root"]
    D --> H{"Over budget?"}
    F --> H
    G --> H
    H -->|"Root over"| I["Drop the lowest-scored shortcut, oldest first"]
    H -->|"A page over"| J["Shorten that page's lowest-scored entry. Its line stays"]
    H -->|"Everything fits"| K["Check every chunk is still listed once"]
    I --> K
    J --> K
```

## Where the budgets live

The root and each directory page have separate 512-token budgets. Shortcuts sit in the root, so dropping a
shortcut never frees room on a page. Each budget therefore has to free its own room, as in the diagram above.

```mermaid
flowchart TB
    subgraph ROOT["Root, one 512-token budget"]
        SC["Shortcuts, each a name and a chunk"]
        PL["One line per directory page"]
    end
    subgraph P1["Page 1, its own 512-token budget"]
        E1["Entries for chunks 1 to 8, each a description and names"]
    end
    subgraph P2["Page 2, its own 512-token budget"]
        E2["Entries for chunks 9 to 16, each a description and names"]
    end
    PL -->|"route"| P1
    PL -->|"route"| P2
    SC -.->|"focus a chunk directly"| E2
```

## Open choices

- **A name that belongs in two chunks.** Moving the name to the newly credited chunk makes it flip on every
  question that alternates between the two. Keeping it on both stops the flipping, but the map no longer says
  which chunk to open first.
- **Misses with no credited chunk.** When the model falls back to `global` and its answer text matches no chunk,
  only the first chunk's score drops. Repeated drops make that chunk the first one the Evictor shortens, with no
  evidence that it was wrong for other questions.
- **Rewrites that exceed the budget.** The Evictor trims the words the Cartographer just added. Passing the
  budget and the current size to the Cartographer, as PEEK does, would avoid this.
