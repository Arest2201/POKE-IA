# Pipeline: Pokémon TCG AI Battle Challenge

**Objetivo:** Top 8 (Simulation ranking + Strategy category)
**Deadline simulación:** 16 de agosto, 2026
**Deadline strategy report:** 13 de septiembre, 2026
**Equipo:** 4 personas
**Engine:** cabt Engine (Matsuo Institute / HEROZ)

---

## Fase 0 — Setup (Día 1, mañana)

Objetivo: tener un submission válido corriendo, sin importar qué tan mal juegue.

- **0.1 Instalación del SDK.** `kaggle_environments`, engine local (`cg-lib`), validar que corre el ejemplo oficial de `agent.py` + `deck.csv`.
- **0.2 Interfaz del agente.**
  ```python
  def agent(obs_dict: dict) -> list[int]:
      return [indice_dentro_de_obs_dict["select"]["option"]]
  ```
  Wrap completo en try/except. Fallback: primera acción legal disponible. **Un crash = derrota automática**, esto es innegociable.
- **0.3 Deck.csv.** 60 IDs de carta, uno por línea, usando los decks ya definidos por el equipo. `all_card_data()` para resolver IDs si hace falta.
- **0.4 Submit de validación.** Bot con acciones random-legales. Objetivo: confirmar formato del `.tar.gz`, que no haya timeout, que entre a matchmaking. **Hacer esto temprano, no al final del día.**

Responsable sugerido: Persona A.

---

## Fase 1 — Parser de Estado

Objetivo: traducir `Observation` del engine a features utilizables por heurística y (después) por la red.

- **1.1 Mapeo de `Observation.current`.**
  - `players[0]`, `players[1]` → `PlayerState` (vos y rival)
  - `stadium`, turno, primer/segundo jugador
- **1.2 Extracción de `PlayerState`.**
  - `active`, `bench` (máx. 5), `hand` (propia; del rival solo `handCount`)
  - `prize` (cartas boca abajo = `None`, esto ES la información oculta modelada por el engine)
  - `deckCount`, `discard`, status conditions (`poisoned`, `burned`, `asleep`, `paralyzed`, `confused`)
- **1.3 Vector de features accionables.** No hace falta el vector NumPy completo todavía — solo lo que la heurística de Fase 2 va a consumir: HP totales, energía lista, ventaja de board, prizes restantes propios vs. rival.
- **1.4 (Diferido a BC) Estandarización Z-score.** $z = \frac{x-\mu}{\sigma}$ sobre variables continuas — se aplica recién cuando haya red neuronal entrenando sobre este vector. No es necesaria para la heurística de v1.

Responsable sugerido: Persona B.

---

## Fase 2 — Evaluador Heurístico (v1, sin red neuronal)

Objetivo: función de valor manual, mejor que random, para destrabar la búsqueda antes de tener BC.

- **2.1 Scoring function:**
  ```
  score = w1*(mis_prizes_restantes - prizes_rival)
        + w2*(HP_total_mio - HP_total_rival)
        + w3*(energia_lista_para_atacar)
        + w4*(ventaja_de_board)
        - penalizacion_pases_innecesarios
  ```
- **2.2 Ajuste de pesos a ojo** con partidas de prueba locales (no necesita ser óptimo, necesita ser razonable).
- **2.3 Lógica específica por deck.** Reglas hardcodeadas simples (ej. priorizar evolución antes de atacar si hay pieza clave en banca). Alto ROI para el tiempo disponible.

Responsable sugerido: Persona B + D (lógica de deck).

---

## Fase 3 — Búsqueda (v1: greedy/minimax superficial)

Objetivo: usar la heurística de Fase 2 para elegir la mejor acción, sin necesidad de reimplementar las reglas del juego.

- **3.1 Search API del engine** (reemplaza simulación manual):
  ```
  search_begin(obs)              → clona el estado actual, genera SearchState
  search_step(search_id, select) → prueba una acción hipotética
  search_end() / search_release(id) → libera memoria
  ```
- **3.2 Greedy 1-ply.** Evaluar cada acción legal con la heurística de Fase 2, elegir la de mayor score.
- **3.3 Minimax 2-3 ply (si el tiempo por movimiento lo permite).** Asumir que el rival también juega greedy con la misma heurística. **Profiling obligatorio** contra el límite de tiempo por movimiento del engine.

Responsable sugerido: Persona C.

---

## Fase 4 — Testing y Submit v1

- **4.1 Test local end-to-end:**
  ```python
  from kaggle_environments import make
  from agent import agent

  with open("deck.csv") as f:
      deck = [int(line) for line in f.readlines() if line.strip()]

  env = make("cabt", configuration={"decks": [deck, deck]})
  env.run([agent, agent])
  with open("result.html", "w") as f:
      f.write(env.render(mode="html"))
  ```
- **4.2 Debug visual** con `visualize_data()` / `render(mode="html")` para revisar decisiones jugada a jugada.
- **4.3 Submit final v1.** Idealmente noche del día 2. Dejar rankeando para tener señal real del leaderboard.

Responsable sugerido: Todo el equipo (integración).

> **Checkpoint: fin de v1 (~día 2).** A partir de acá, todo lo siguiente es iteración sobre un bot que ya rankea — no se empieza a competir recién en la Fase 5.

---

## Fase 5 — Behavioral Cloning (días ~3-7, condicional)

Objetivo: reemplazar la heurística manual por una red entrenada.

- **5.1 Validación del dataset (empieza en paralelo desde el día 1, no bloquea el v1).**
  - **Escenario A:** episode datasets públicos de Kaggle alcanzan → parsear a estado/acción (~1 día).
  - **Escenario B:** no alcanzan → generar partidas propias vía self-play del v1 heurístico (~1.5-2 días).
- **5.2 Dataset estructurado.** CSV/tensor de pares (Estado $X$, Acción $Y$).
- **5.3 Arquitectura Red Dual (PyTorch).**
  - Policy Head → $P(a|s)$
  - Value Head → $v \in [-1, 1]$
- **5.4 Loss combinada.** Cross-Entropy (política) + MSE (valor).
- **5.5 Integración.** La red reemplaza al evaluador heurístico de Fase 2 dentro del mismo esqueleto de búsqueda de Fase 3.
- **5.6 Testing contra leaderboard.** Comparar ranking de v1 (heurística) vs. v_BC para confirmar mejora real antes de descartar el fallback heurístico.

Tiempo estimado total: **3-5 días** según escenario. Target: BC integrado entre día 5-7, dejando buffer antes del 16 de agosto.

---

## Fase 6 — Belief State + MCTS avanzado (backlog, si hay tiempo)

Objetivo: manejar información oculta del rival de forma explícita en la búsqueda.

- **6.1 Distribución hipergeométrica** de cartas restantes en el mazo rival:
  $$P_{hyper}(x) = \frac{\binom{K}{x}\binom{N-K}{n-x}}{\binom{N}{n}}$$
- **6.2 Prior bayesiano ajustado por meta** (requiere `W_meta(x)`, diccionario de ratios de uso — construcción manual/hardcodeada en v1, scraper automatizado queda para después):
  $$P_{adj}(x) = \frac{P_{hyper}(x) \cdot W_{meta}(x)}{\sum_i P_{hyper}(i) \cdot W_{meta}(i)}$$
- **6.3 (Opcional, no v1) Transformada Z de la distribución** — codifica $p_x$ como función generatriz $P(z) = \sum_x p_x z^{-x}$, útil solo si se necesita la distribución conjunta de varios tipos de carta simultáneos. No aporta nada extra sobre la hipergeométrica simple para el caso de una carta a la vez.
- **6.4 Muestreo estocástico** de manos rivales hipotéticas usando $P_{adj}(x)$.
- **6.5 MCTS con determinización**, usando `search_begin`/`search_step` del engine sobre cada tablero determinista muestreado.
- **6.6 PUCT** guiado por la política/valor de la red de BC:
  $$a_t = \arg\max_a \left( Q(s,a) + c_{puct} \cdot P(s,a) \frac{\sqrt{\sum_b N(s,b)}}{1+N(s,a)} \right)$$
- **6.7 Action masking** de nodos ilegales (probabilidad $-\infty$ antes de softmax).

---

## Fase 7 — Self-Play (backlog, post-deadline de simulación o si sobra tiempo)

- **7.1** Loop de self-play contra iteraciones históricas del propio agente.
- **7.2** Recolección de tripletes $(s, \pi, z)$.
- **7.3** Backprop minimizando divergencia KL entre predicción inicial y distribución de acción de MCTS.

No es una fase de la v1 ni prioridad antes del 16 de agosto — es infraestructura de mejora continua para las semanas siguientes, y potencialmente insumo para el reporte de la categoría Strategy.

---

## Resumen de timeline

| Fase | Cuándo | Estado |
|---|---|---|
| 0-4 (v1: heurística + greedy/minimax) | Día 1-2 | **Crítico, bloquea todo lo demás** |
| 5 (BC) | Día 3-7 (validación de datos desde día 1 en paralelo) | Condicional a validar dataset |
| 6 (belief state + MCTS) | Día 7-11 | Si BC deja margen de tiempo |
| 7 (self-play) | Post día 11 / después del 16 de agosto | Backlog |
| Strategy report | Hasta 13 de septiembre | En paralelo, documentar decisiones desde el día 1 |

## Restricciones del engine a tener presentes en todas las fases

- 1 deck fijo por submission (no se elige dinámicamente en partida).
- Hasta 5 submissions/día como equipo.
- Límite de tiempo por movimiento — perfilar siempre antes de subir a producción.
- El agente nunca debe crashear ni devolver una acción ilegal.
