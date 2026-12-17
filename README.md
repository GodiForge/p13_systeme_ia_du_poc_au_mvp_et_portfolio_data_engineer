# Puls-Events — Du POC au MVP Scalable : Chatbot RAG Culturel

> **Projet 13 · Étude de design technique & Pilotage Data / IA · Puls-Events** — Industrialisation du moteur de recherche sémantique et de recommandation culturelle RAG (Open Agenda) validé lors du POC de novembre 2026 vers un service API REST haute disponibilité, géolocalisé, doté d'une mémoire conversationnelle, d'une recherche web temps réel (`smolagents`) et d'une observabilité continue sur Google Cloud Platform.

| Indicateur clé | Valeur cible / retenue |
| :--- | :--- |
| **Durée & Cadence** | **12 semaines effectives** (déc. 2026 – fin fév. 2027, hors congés de fin d'année) · alternance 3 j/semaine (`36,0 j` ouvrés : `26,0 j/h` dev + `5,0 j/h` buffer + `5,0 j` cér./passation) |
| **Périmètre données** | France entière : **46 588 événements actifs** relevés au 17/12/2026 (`~62 900` chunks mesurés ; marge haute calibrée à **~50 000 év. / ~67 500 chunks**) + archive froide GCS + web temps réel |
| **Latence & SLA** | Médiane **p50 < 2,0 s** · **p95 < 3,0 s** (hors fallback web) · disponibilité **99,0 %** (7h–23h) · pics **50 requêtes simultanées** (`~25 req/s` à p50 ; capacité autoscalée `100`) |
| **Stack cible** | **GCP** (`Cloud Run`, `Cloud Scheduler`, `Memorystore Redis`, `GCS`, `Secret Manager`) · **Qdrant Cloud** (`eu-west`) · **Mistral AI** · **LangChain** · **`smolagents`** · **FastAPI** · **Langfuse** · **Ragas** · **GitHub Actions** |
| **Budget FinOps** | **3 450 €** en investissement initial (*Build*) · **~198 €/mois** en exploitation (*OPEX* pour 50 000 req/mois ; **~1 000 €/mois** à ×10) — tout en euros (`~0,92 €/USD`) |
| **Baseline POC (P11)** | `1 496` événements propres · `2 020` vecteurs · `6/6` tests `pytest` (`8,80 s`) · ciblage ville Top-5 **100 %** · Ragas **0,8309 / 0,8113** (Recall `0,8750` · Sim. `0,9238`) |

* **Entreprise & Commanditaire** : Puls-Events — Jérémy (Responsable technique / Lead Tech)
* **Auteur & Rôle** : Mikaël Godinho — Data Engineer en alternance (spécialisation NLP & bases vectorielles)
* **Portfolio & Réseaux** : [GitHub / Portfolio GodiForge](https://github.com/GodiForge) · [POC P11 : p11-puls-events-rag](https://github.com/GodiForge/p11-puls-events-rag) · [LinkedIn](https://www.linkedin.com/in/mikael-godinho/)

---

## 1. Contexte du projet et héritage du POC (P11)

**Puls-Events** édite une plateforme web dédiée à la découverte et au suivi d'événements culturels en temps réel (concerts, expositions, spectacles vivants, ateliers, festivals) collectés principalement depuis l'API publique **Open Agenda** (OpenDataSoft v2.1).

En novembre 2026 (Projet 11), un **POC local** (`Python 3.12`, `LangChain`, `Faiss CPU`, `Mistral AI`, `Streamlit`) a validé la faisabilité d'un moteur de recherche sémantique sur la région **Centre-Val de Loire** (6 départements, fenêtre glissante `< 1 an`) :

* **1 496 événements** propres indexés sur `1 500` fiches brutes collectées (**2 020 chunks** de 650 caractères avec chevauchement de 100 et en-tête contextuel, vectorisés en **1 024 dimensions** via `mistral-embed`) ;
* **6/6 tests unitaires `pytest`** validés sur le périmètre géographique, temporel et les métadonnées (en `8,80 s`) ;
* **100 % (10/10 villes)** de réussite sur le ciblage géographique Top-5, latence moyenne locale de **2,06 s** et coût API total inférieur à **0,15 €** ;
* **Scores Ragas** (jeu annoté de `12 Q/R`, dont 2 questions pièges hors zone sur Marseille et Lyon) : **0,8309** (*Faithfulness*), **0,8113** (*Answer Relevancy*), **0,8750** (*Context Recall*) et **0,9238** (*Answer Similarity*), **sans hallucination majeure relevée** sur ce jeu de test.

L'objectif du **Projet 13** est de concevoir et piloter l'industrialisation de ce prototype mono-utilisateur vers un **MVP national scalable, sécurisé, conforme au RGPD et économiquement maîtrisé**.

### Synthèse comparative : POC (P11) vs MVP (P13)

| Dimension | POC Validation (Nov. 2026) | MVP Production (Déc. 2026) |
| :--- | :--- | :--- |
| **Périmètre & Volume** | Centre-Val de Loire uniquement (`1 496` événements propres, `2 020` chunks) | France entière (**46 588** actifs relevés au 17/12/2026, `~62 900` chunks mesurés ; marge haute **~50 000 év. / ~67 500 chunks**) + archive froide GCS + web temps réel |
| **Base vectorielle** | `Faiss` local en RAM (`IndexFlatL2`), recherche exacte, post-filtrage ville en Python | **Qdrant Cloud managé (`eu-west`)**, index `HNSW`, pré-filtrage natif sur payloads, dédup récurrences + Reranker **`BAAI/bge-reranker-v2-m3` (FR)** |
| **Modèles IA & Agents** | `mistral-embed` (1 024D) + `mistral-small-latest` sans accès externe | Conservation `mistral-embed` + routage `mistral-small-latest` / `ministral-8b-latest` + agent **`smolagents`** en fallback |
| **Mémoire & État** | *Stateless* (aucun historique entre deux requêtes) | Mémoire glissante (**10 tours**) dans **Memorystore Redis** avec TTL RGPD de 30 jours |
| **Interface & Déploiement** | Application locale `Streamlit` lancée en CLI | **API REST FastAPI** conteneurisée sur **GCP Cloud Run** (autoscaling, JWT Bearer, CI/CD GitHub Actions) |
| **Qualité & Observabilité** | `6` tests `pytest` locaux + évaluation Ragas ponctuelle (`12 Q/R`) | Monitoring temps réel **Langfuse**, widget CSAT utilisateur et benchmark **Ragas** automatisé (PR `rag_engine/`, `prompts/`, `vectorstore/` & hebdo) |

---

## 2. Analyse des besoins, défis techniques et KPIs

### 2.1 Exigences non fonctionnelles et contraintes de production

* **Couverture nationale & Engagement** : couvrir l'ensemble du territoire français (**46 588 événements actifs** relevés au 17/12/2026 sur la fenêtre `aujourd'hui → +1 an`, dont `8 644` en Île-de-France et `5 172` à Paris, soit `~62 900` chunks mesurés au ratio POC de `1,35` chunk/événement ; marge haute calibrée à `~50 000` événements / `~67 500` chunks) et augmenter le taux de clic vers les fiches Open Agenda.
* **Performance & Disponibilité** : latence médiane **p50 < 2,0 s** et **p95 < 3,0 s** (hors déclenchement de la recherche web externe), **SLA cible de 99,0 %** sur la plage 7h–23h, pics jusqu'à **50 requêtes simultanées** (`~25 req/s` à la médiane `p50 = 2,0 s` ; capacité maximale autoscalée de `10 × 10 = 100` requêtes simultanées).
* **Intégration API REST** : exposition d'une API standardisée (**FastAPI** + contrat **OpenAPI/Swagger**) consommable directement par le front-end existant de Puls-Events sans refonte applicative.
* **Langue & RGPD** : interface et compréhension en **français uniquement** pour le MVP ; consentement explicite (*opt-in*) avant stockage de la commune ou de l'historique conversationnel, conservation maximale de **30 jours** dans Redis.

### 2.2 Réponse aux quatre défis fonctionnels identifiés

| Défi fonctionnel | Limite constatée au POC (P11) | Réponse architecturale apportée au MVP (P13) |
| :--- | :--- | :--- |
| **1. Mémoire conversationnelle** | Chatbot *stateless* : impossible d'enchaîner des relances naturelles (*« Et le week-end prochain ? »*, *« Plutôt gratuit »*). | Fenêtre glissante des **10 derniers échanges** stockée dans **Memorystore (Redis)** par `session_id` (TTL 30 j), avec réécriture contextuelle de la requête (`ministral-8b-latest`) avant recherche vectorielle. |
| **2. Contexte géographique optimisé** | Priorisation heuristique en post-traitement Python sur les 6 départements du Centre-Val de Loire. | Extraction automatique de la ville/département (NER léger + géolocalisation déclarative ou IP/GPS ville) et **pré-filtrage natif sur les métadonnées Qdrant** (`ville`, `departement`, rayon). |
| **3. Recherche web en temps réel** | Incapacité à répondre sur un événement absent d'Open Agenda ou publié très récemment. | Agent IA léger **`smolagents`** (Hugging Face) couplé à **Serper API**, déclenché uniquement en **fallback** lorsque le score Qdrant est **< 0,65** ou sur détection d'intention « actualité immédiate » (**< 7 jours** via règles/regex dédiées). **Timeout HTTP Serper strict de `1,8 s`** et plafond à **10 %** du trafic. |
| **4. Monitoring de performance** | Évaluation ponctuelle hors-ligne via script CLI (`06_evaluate_rag.py` avec Ragas) sans suivi en production. | Observabilité temps réel via **Langfuse** (latences p50/p95, tokens, coûts, traces d'erreurs), widget de feedback **CSAT (1 à 5)** et exécution automatisée du jeu de non-régression **Ragas** sur les PR touchant `rag_engine/`, `prompts/` ou `vectorstore/` ainsi qu'en run hebdomadaire. |

### 2.3 Utilisateurs cibles et cas d'usage (CU)

* **Grand public (`CU-01` à `CU-03`)** : recherche géolocalisée ciblée (*« Quels concerts de jazz gratuits ont lieu à Tours ce week-end ? »*), suivi multi-tours via mémoire Redis (*« Et si je préfère une exposition la semaine prochaine ? »*) et actualité fraîche via `smolagents` (*« Y a-t-il un festival annoncé hier soir à Orléans ? »*).
* **Équipe Produit & Marketing (`CU-04`)** : suivi du score CSAT moyen, du taux de clic sur les liens Open Agenda et des thématiques les plus demandées par ville.
* **Équipe Tech & Data (`CU-05`)** : consommation de l'endpoint sécurisé `POST /v1/chat` via Swagger et alertes automatiques en cas de dérive de latence ou de budget API.

### 2.4 Critères de réussite mesurables (KPIs MVP)

| Indicateur clé (KPI) | Baseline POC (P11) | Cible MVP (P13) | Outil & Fréquence de mesure |
| :--- | :---: | :---: | :--- |
| **Fidélité RAG (*Faithfulness*)** | `0,8309` (sur `12 Q/R`) | **>= 0,85** (taux d'hallucination maîtrisé) | Pipeline Ragas hebdomadaire (`50` requêtes) |
| **Pertinence (*Answer Relevancy*)** | `0,8113` (sur `12 Q/R`) | **>= 0,85** | Pipeline Ragas hebdomadaire + audit manuel |
| **Ciblage géographique Top-5** | `100 %` (`10/10` CVL) | **>= 98 %** (échelle nationale) | Tests automatisés `pytest` + logs Qdrant |
| **Latence de réponse** | `2,06 s` (moyenne locale) | **p50 < 2,0 s** \| **p95 < 3,0 s** *(hors fallback web)* | Traces temps réel Langfuse & Cloud Monitoring |
| **Satisfaction utilisateur (CSAT)** | Non mesurée | **>= 3,8 / 5** (`> 75 %` pouces haut) | Widget de feedback intégré à la réponse chat |
| **Disponibilité & Taux d'erreur** | Démo locale ponctuelle | **Uptime >= 99 %** \| **Erreurs < 2 %** | Health checks Cloud Run + alertes Cloud Logging |

---

## 3. Architecture technique cible et choix Cloud

### 3.1 Veille technique et choix du Cloud Provider : GCP (`europe-west1`) + Qdrant Cloud (`eu-west`) + Mistral AI

Une veille comparative sur les trois principaux *hyperscalers* pour un trafic MVP de 50 000 requêtes/mois montre que **Google Cloud Platform** offre le meilleur compromis opérationnel, réglementaire et financier *(tous les montants sont exprimés en euros ; conversions indicatives à `~0,92 €/USD`)* :

| Critère d'évaluation | Google Cloud Platform (Retenu) | Amazon Web Services (AWS) | Microsoft Azure |
| :--- | :--- | :--- | :--- |
| **Serverless & Conteneurs** | **Cloud Run** : déploiement Docker direct, HTTPS/TLS natif, scale-to-zero ou `min=1`, concurrence par conteneur. **[OPTIMAL]** | Fargate / App Runner : robuste mais configuration réseau (VPC, ALB, IAM) plus lourde en alternance. | Container Apps : bonnes performances mais intégration Entra ID et registres plus complexe. |
| **Écosystème IA & Agents** | Partenariat natif **Hugging Face** (`smolagents`), accès direct **Vertex AI** et API **Mistral AI** (UE). **[OPTIMAL]** | Amazon Bedrock (supporte Mistral), mais davantage de plomberie SDK pour les agents open source. | Très orienté Microsoft / Azure OpenAI (moins aligné avec la stack Python open source). |
| **Base Vectorielle & Persistance** | **Qdrant Cloud managé (`eu-west`, SSD persistant)** + **Memorystore Redis** managé *(Cloud Run réservé aux services stateless)*. | OpenSearch Serverless (coût plancher élevé `~322 €/mois`) ou EC2/ECS + Qdrant. | Azure AI Search (tarification par unités peu flexible au démarrage). |
| **OPEX mensuel estimé (50K req)** | **~198 € / mois** (facturation à la seconde Cloud Run, sans NAT/ALB lourd) **[MEILLEUR TCO]** | `~250 € / mois` (surcoût ALB + NAT Gateway) | `~275 € / mois` (coût fixe plus élevé des instances managées) |
| **Courbe d'apprentissage** | Très rapide : CLI `gcloud` intuitive, logs centralisés immédiats. | Courbe plus raide (gestion fine IAM et VPC). | Moyenne (interface portail dense, couplage Microsoft). |

**Décision architecturale — Hébergement principal en Europe** : infrastructure applicative sur **GCP (`europe-west1` Belgique)**, cluster **Qdrant Cloud managé (`eu-west`)** et API **Mistral AI** hébergée en UE — **hors fallback ponctuel Serper API** (prestataire US, `~10 %` des requêtes, sans identifiant utilisateur ni historique).

**Arbitrage Qdrant Cloud vs Vertex AI Vector Search** : **Qdrant** offre un filtrage complexe natif sur les payloads (`ville`, `departement`, `date_debut`, `date_fin`, `is_free`) pendant la traversée du graphe HNSW, une mise en œuvre légère pour `50 000` à `200 000` vecteurs et un coût fixe nettement inférieur (**~55 €/mois** contre **> 150 €/mois** sur Vertex AI). Les modèles **Mistral AI** (`mistral-embed` 1 024D + `mistral-small-latest`) sont conservés pour la cohérence francophone et la capitalisation directe sur le code du POC.

### 3.2 Schéma d'architecture par responsabilités

L'architecture est découpée selon les responsabilités réelles d'un système **RAG / IA** : **Orchestration & CI/CD**, **Ingestion Batch nocturne (`03h00`)**, **Index & Moteur RAG**, **API, LLM & Gouvernance** et **Flux Temps Réel utilisateur**.

```mermaid
flowchart LR
    subgraph ORCH["Orchestration · CI/CD · Alertes"]
        direction TB
        SCH["Cloud Scheduler<br/>Batch nocturne 03h00"]
        GHA["GitHub Actions<br/>ruff · mypy · pytest · Ragas"]
        MON["Cloud Monitoring<br/>Budget 50/80/100 % · Slack"]
    end

    subgraph ING["Ingestion Batch · 03h00"]
        direction LR
        OA["Open Agenda<br/>46 588 actifs"]
        ETL["Cloud Run Job · Python<br/>Dédup · CEDEX · /exports/parquet"]
        EMB["Mistral AI<br/>Chunking & embeddings 1 024D"]
        GCS[("Cloud Storage · GCS<br/>Archives Parquet & backups")]
        OA --> ETL --> EMB
        ETL --> GCS
    end

    QDR_B[("Qdrant Cloud · eu-west<br/>Index HNSW")]

    SCH -.-> ETL
    EMB -->|"Upsert"| QDR_B
    QDR_B -.->|"Snapshot / jour"| GCS
```

```mermaid
flowchart LR
    subgraph RT["Temps Réel · Flux Utilisateur"]
        direction LR
        FE["Front Puls-Events<br/>Widget Web & Mobile"]
        RED[("Redis Memorystore · 1 Go<br/>10 tours (30 j) · Cache exact (15 m)")]
        WEB["smolagents · Serper<br/>Fallback < 0,65 / actu < 7 j*"]
        FB["Suivi & Droits<br/>CSAT · DELETE /history"]
    end

    subgraph RAG["Index & Moteur RAG"]
        direction TB
        QDR[("Qdrant Cloud · eu-west<br/>HNSW · Pré-filtres ville & dates")]
        LC["LangChain<br/>Reranker bge-reranker-v2-m3 (FR)<br/>Dédup event_uid → Top-3"]
    end

    subgraph API_GOV["API, LLM & Gouvernance"]
        direction TB
        API["FastAPI · Cloud Run<br/>SSE · JWT · 20 req/h/IP"]
        LLM["Mistral AI · UE<br/>mistral-small / ministral-8b"]
        LF["Langfuse · Observabilité<br/>Traces · CSAT · SHA-256+sel (90 j)"]
        SEC["RGPD & Secret Manager<br/>Opt-in · Ville · TTL 30 j"]
    end

    FE -->|"1. POST /v1/chat"| API
    API -->|"2. Requête"| LC
    LC <-->|"3. Mémoire / Cache"| RED
    LC <-->|"4. Top-20 pré-filtré"| QDR
    LC <-.->|"5. Fallback Web (1,8 s)"| WEB
    LC -->|"6. Top-3 + Hist."| LLM
    FB -->|"7. Traces / CSAT"| LF
    LLM -.-> LF
    API -.-> SEC
```

*\* Serper API (prestataire US, ~10 % des requêtes) : seule la requête texte est transmise, sans identifiant utilisateur ni historique.*

### 3.3 Détail des couches, scalabilité et conformité RGPD

* **Initialisation `/exports/parquet` & synchronisation différentielle** : l'API `/records` étant plafonnée à `10 000` résultats, l'initialisation nationale passe par `/exports/parquet`, suivie chaque nuit à `03h00` d'une synchronisation différentielle sur `updatedat`. Le pipeline applique une **séparation chaud/froid** : upsert des événements actifs (`aujourd'hui → +1 an`) dans **Qdrant Cloud**, et archivage Parquet sur **GCS** avant purge des fiches expirées.
* **Indexation HNSW & Pré-filtrage natif** : le passage d'`IndexFlatL2` (Faiss en RAM) à **Qdrant Cloud HNSW** (`m=16`, `ef_construct=128`) vise un temps de recherche vectorielle **< 15 ms** jusqu'à `100 000` chunks (rappel cible `> 98 %`), avec pré-filtrage natif sur `ville`, `departement`, `date_debut`, `date_fin` et `is_free` pendant la traversée du graphe après normalisation casse/accents/CEDEX.
* **Déduplication & Reranking multilingue** : les séances d'un même atelier récurrent sont regroupées dès l'ETL, puis un reranker Cross-Encoder multilingue (**`BAAI/bge-reranker-v2-m3`**, adapté au français) suivi d'une déduplication par `event_uid` réduit les 20 candidats Qdrant aux **3 événements les plus pertinents et distincts**.
* **Cache exact normalisé (Redis)** : instance **Memorystore for Redis Basic 1 Go** combinant historique glissant (`10 tours`, `TTL 30 j`) et **cache exact LRU (`TTL 15 min`)** indexé sur une clé `SHA-256` (`ville + période + intention`), excluant les relances multi-tours dépendantes de l'historique.
* **Modularité, Autoscaling & CI/CD** : packages Python typés Pydantic (`ingestion/`, `vectorstore/`, `rag_engine/`, `web_agent/`, `memory/`, `api/`). FastAPI est exposé directement sur **Cloud Run** *(API Gateway GCP managé reporté en V2 pour maîtriser les coûts)*, avec autoscaling `min=1` (limitation des *cold starts*) à `max=10` instances (`10 req` concurrentes/conteneur = `100` simultanées, soit une marge `×2` face au pic de `50` simultanées). **GitHub Actions** exécute `ruff`, `mypy` et `pytest` à chaque push/PR ; le gate **Ragas (`25 Q/R`, bloquant si `Faithfulness < 0,83`)** est déclenché uniquement sur les PR touchant `rag_engine/`, `prompts/` ou `vectorstore/` ainsi qu'en exécution hebdomadaire.
* **Observabilité & Conformité RGPD (*Privacy-by-Design*)** :
  * recueil d'un consentement **opt-in** et stockage limité au **nom de la commune** (aucune coordonnée GPS exacte conservée) ;
  * en cas de fallback web **Serper API** (prestataire US, `~10 %` des requêtes), seule la requête texte est transmise, sans identifiant utilisateur ni historique ;
  * expiration automatique **TTL `30 jours`** dans Redis ; **pseudonymisation** des identifiants par hachage **`SHA-256 + sel`** dans **Langfuse** (rétention distincte de **`90 jours`** à des fins d'observabilité qualité, hors textes nominatifs) ;
  * droit à l'effacement (Art. 17) via `DELETE /v1/users/{user_id}/history` ;
  * authentification **JWT Bearer** avec rotation des clés, chiffrement **TLS 1.3** / **AES-256**, rate limiting (`20 req/h/IP`) et centralisation des secrets dans **Google Secret Manager**.

---

## 4. Plan de projet, macro backlog et gestion des risques

### 4.1 Cadence, phases et jalons Go / No-Go (12 semaines effectives)

Sur 12 semaines effectives (décembre 2026 à fin février 2027, **hors congés de fin d'année** — prévoir un décalage calendaire de `+1 à +2 semaines` en cas de fermeture Noël / Jour de l'An), la capacité alternance (3 j/semaine) est de **36,0 jours ouvrés exacts** : **26,0 j/h dev** (`15,5` *Must-Have* + `7,5` *Should-Have* + `3,0` transverses P5–P6) + **5,0 j/h buffer risques** (réparti S1–S11, dont `1,5 j` en S11) + **5,0 j cérémonies / revues / passation**.

| Phase | Période & Charge exacte | Activités principales | Livrables & Jalons Go / No-Go |
| :--- | :--- | :--- | :--- |
| **1. Cadrage & Setup Cloud** | S1–S2 (`4,0 j/h` + `1,0` buf. + `1,0` cér. = `6 j`) | Design, projets GCP (`dev/staging/prod`), Secret Manager, CI/CD, Qdrant Cloud (`US-01` `2,5 j` + init `US-02` `1,5 j`) | Infra IaC + Repo structuré · **J1 : Design (fin S2)** |
| **2. Pipeline ETL & RAG Core** | S3–S5 (`7,5 j/h` + `1,0` buf. + `0,5` cér. = `9 j`) | `/exports/parquet`, CEDEX, dédup, HNSW, `bge-reranker-v2-m3`, FastAPI (`solde US-02` `1,0` + `US-03` `2,5` + `US-04` `2,5` + `US-05` `1,5`) | Job Cloud Run + Qdrant peuplé + `POST /v1/chat` · **J2 : Alpha (fin S5)** |
| **3. Mémoire, Géoloc & Web** | S6–S8 (`7,0 j/h` + `1,0` buf. + `1,0` cér. = `9 j`) | Redis 10 tours, pré-filtrage géo natif, `smolagents` + Serper `1,8 s` (`US-06` `2,5` + `US-07` `1,5` + `US-08` `3,0`) | Chatbot MVP v2 complet · **J3 : Bêta (fin S8)** |
| **4. Monitoring & RGPD** | S9–S10 (`4,5 j/h` + `0,5` buf. + `1,0` cér. = `6 j`) | Langfuse, pseudon. `SHA-256 + sel` (`90 j`), `DELETE`, cache exact `15 m`, opt-in (`US-09` `2,5` + `US-10` `2,0`) | Dashboard Langfuse + Registre RGPD & tests JWT |
| **5. Charge & Optimisation** | S11 (`1,5 j/h` + `1,5` buf. = `3 j`) | Tests Locust (`25 → 50 → 100` req simultanées, `~25 req/s` à p50), tuning cache exact Redis, Ragas (`50 Q/R`) | Rapport de perf. & benchmark Ragas |
| **6. Mise en Prod & Doc** | S12 (`1,5 j/h` + `1,5` cér./pass. = `3 j`) | MEP Prod, bascule DNS / routage natif Cloud Run + FastAPI (*API Gateway V2*), runbook & passation | MVP en prod + Runbook · **J4 : Prod (fin S12)** |
| **TOTAL** | **12 sem. (`36,0 j` ouvrés)** | **`26,0 j/h` dev + `5,0 j/h` buffer + `5,0 j` cér./passation** | **Alignement exact capacité & backlog MoSCoW** |

### 4.2 Macro backlog priorisé (MoSCoW)

| Priorité | User Stories | Charge | Périmètre fonctionnel |
| :--- | :--- | :---: | :--- |
| **MUST-HAVE** | `US-01` à `US-07` | **15,5 j/h** | Infra GCP & CI/CD (`2,5 j`), ETL `/exports/parquet` + `updatedat` + CEDEX + GCS (`2,5 j`), Qdrant Cloud HNSW + snapshots (`2,5 j`), Moteur RAG + `bge-reranker-v2-m3` + dédup `event_uid` (`2,5 j`), API FastAPI SSE/JWT/Swagger (`1,5 j`), Mémoire Redis 10 tours + reformul. `ministral-8b` (`2,5 j`), Pré-filtrage géolocalisé (`1,5 j`). |
| **SHOULD-HAVE** | `US-08` à `US-10` | **7,5 j/h** | Agent web `smolagents` + Serper (`1,8 s`, plafond `10 %`) (`3,0 j`), Observabilité Langfuse + pseudon. `SHA-256 + sel` (`90 j`) + alertes GCP (`2,5 j`), RGPD `DELETE /v1/users/{id}/history` + cache exact Redis `15 m` + gate Ragas CI (`2,0 j`). |
| **TRANSVERSE** | `P5–P6` | **3,0 j/h** | Tests Locust (`25 → 50 → 100` sim.), tuning cache/Ragas `50 Q/R`, déploiement Prod, bascule DNS/Cloud Run et runbook d'exploitation. |
| **COULD-HAVE** | `US-11` à `US-12` | `5,0 j/h` | Endpoint `POST /v1/feedback` CSAT + widget démo (`2,0 j`), connecteur multi-sources billetteries / offices de tourisme (`3,0 j`). |
| **WON'T-HAVE** | `US-13` | Hors MVP | Support multilingue (EN/ES), recommandation vocale, réservation/paiement intégré de billets (reportés V2). |

*TOTAL cœur MVP : **`26,0 j/h`** (`15,5 + 7,5 + 3,0`) + `5,0 j/h` buffer réparti = `31,0 j` (+ `5,0 j` cérémonies/passation = **`36,0 j`** ouvrés).*

### 4.3 Registre des risques et plan de mitigation (Criticité = P × I)

Les 3 risques critiques (score `6`) font l'objet de mesures architecturales préventives dès la Phase 1 :

| ID | Risque | Crit. | Stratégie de prévention et plan de mitigation |
| :---: | :--- | :---: | :--- |
| **R1** | Latence > 3 s en pic de charge ou appel web | **6 · Élevée** | Cache exact normalisé Redis (`SHA-256`, `TTL 15 min`, hors relances, `~20 %` des requêtes), streaming SSE et timeout HTTP strict `1,8 s` sur l'appel Serper (repli direct sans boucle agent). |
| **R2** | Hallucination ou mélange d'un même lieu (cas `Q06`) | **6 · Élevée** | Reranker `BAAI/bge-reranker-v2-m3` (FR) + dédup `event_uid` (`Top-3` distincts), regroupement des ateliers multi-dates et Ragas hebdomadaire. |
| **R3** | Perte ou corruption d'index au redémarrage | **6 · Élevée** | Remplacement de Faiss en RAM par **Qdrant Cloud managé** (`eu-west`, SSD persistant) + snapshots quotidiens automatisés vers GCS. |
| **R4** | Indisponibilité / quota API recherche web | **4 · Moyenne** | Déclenchement conditionnel (`< 0,65` ou intention actu `< 7 j`), plafond `10 %`, requête sans ID utilisateur et repli gracieux sur Qdrant seul. |
| **R5** | Dépassement budget Mistral AI ou GCP | **4 · Moyenne** | Alertes GCP à `50 / 80 / 100 %` (+ *kill switch* Pub/Sub optionnel), troncature à `750` tokens input et routage `ministral-8b-latest` sur requêtes simples. |
| **R6** | Données Open Agenda bruitées (2032) ou biais territorial | **4 · Moyenne** | Filtre ODSQL (`aujourd'hui → +1 an`), normalisation casse/CEDEX (`PARIS`/`Paris`), archivage Parquet GCS avant purge et schema check bloquant. |
| **R7** | Retard planning lié à l'alternance (3 j/sem.) | **4 · Moyenne** | Buffer de `5,0 j/h` réparti S1–S11 (dont `1,5 j` en S11) et arbitrage MoSCoW permettant de geler les *Could-Have* (`US-11`/`US-12`). |
| **R8** | Non-conformité RGPD (géoloc / historiques) | **3 · Faible** | Ville seule (zéro GPS exact), opt-in explicite, TTL `30 j` Redis, pseudonymisation `SHA-256 + sel` (`90 j` Langfuse) et Serper US sans identifiant utilisateur. |

---

## 5. Estimation des coûts FinOps (Build & OPEX — 100 % en euros)

> *Conversions indicatives à **`~0,92 €/USD`** sur la base des grilles tarifaires publiques éditeurs.*

### 5.1 Investissement initial (BUILD) : **3 450 €**

| Poste de dépense (Build) | Détail et hypothèses de calcul | Total estimé |
| :--- | :--- | :---: |
| **Ressources humaines (Alternant)** | 3 mois d'alternance Data Engineer (hypothèse indicative de coût chargé après aides : `~1 050 €/mois`, variable selon l'âge et le contrat) | **3 150 €** |
| **Setup Cloud & Environnements** | Environnements GCP (`dev`, `staging`, `prod`), Artifact Registry, tests de charge, stockage | **140 €** |
| **Indexation initiale & Tests IA** | Vectorisation nationale (`~62 900` chunks mesurés, marge haute `~67 500`, `mistral-embed` à `~0,09 €/1M tok.`, soit `~1,16 €` le 1er passage) + benchmarks Ragas | **60 €** |
| **Accompagnement DPO / Revue Sécu** | Audit interne de conformité RGPD et validation du contrat d'interface API (`0,5 j/h` interne) | **100 €** |
| **TOTAL BUILD** | **Enveloppe globale sur 12 semaines** | **3 450 €** |

### 5.2 Coût d'exploitation mensuel (OPEX) selon la charge

Modélisation indicative sur **1 000 utilisateurs actifs/mois** (**50 000 req/mois**, `750` tokens input / `300` tokens output, `20 %` de hits cache exact Redis hors relances multi-tours) et projection **Scale ×10** (10 000 MAU / **500 000 req/mois**) :

| Service / Composant | Dimensionnement & Usage mensuel | Tarif unitaire | OPEX MVP (`50K req/m`) | Scale ×10 (`500K req/m`) |
| :--- | :--- | :--- | :---: | :---: |
| **Mistral AI : Génération RAG** | `mistral-small-latest` (`40K` req effectives après `20 %` cache exact) · `~12,15 €` | `~0,18 €/1M in` · `~0,55 €/1M out` | **~12 €** | `~120 €` |
| **Mistral AI : Reformulation & Agent LLM** | Multi-tours (`~50 %` req., `ministral-8b`) + synthèses `smolagents` (`~10 %` trafic, 2 étapes) | `~0,09 €/1M` (8b) · `~0,18/0,55 €` (small) | **~4 €** | `~40 €` |
| **Mistral AI : Embeddings & Ragas CI** | `mistral-embed` (`50K` req + `~5 000` nouv. chunks/mois) + marge évaluations CI/hebdo | `~0,09 €/1M tok.` | **~3 €** | `~25 €` |
| **GCP Cloud Run (API + Reranker)** | `min=1` (`2 vCPU / 4 Go`), *request-based* + CPU idle/rafales *(`~105 €/m` en always-on continu)* | `vCPU/s` (`2M` req gratuites) | **~58 €** | `~320 €` |
| **Qdrant Cloud Managé (`eu-west`)** | Cluster dédié `2 vCPU / 4 Go RAM / 20 Go SSD` + snapshots GCS quotidiens | Forfait managé | **~55 €** | `~240 €` |
| **GCP Memorystore (Redis)** | Instance Basic `1 Go` (mémoire 10 tours + cache exact normalisé LRU `15 min`) | `~0,045 €/Go/h` | **~34 €** | `~95 €` |
| **Agent Web (Serper API)** | Fallback `~10 %` des requêtes (`5 000` recherches/mois au MVP, sans ID utilisateur) | `~0,92 € / 1 000 req.` | **~5 €** | `~50 €` |
| **Langfuse + Cloud Logging / Secrets** | Observabilité LLM (Cloud Run léger + Cloud SQL micro, ou palier Cloud UE) + logs/secrets | Forfait infra | **~27 €** | `~110 €` |
| **TOTAL OPEX MENSUEL** | **Somme exacte** | **Mensuel** | **~198 € / mois** | **~1 000 € / mois** |

### 5.3 Cinq leviers d'optimisation FinOps

1. **Cache exact normalisé Redis (`TTL 15 min`)** : clé `SHA-256` (`ville + période + intention`) sur les requêtes fréquentes hors relances multi-tours, sans appeler Qdrant ni Mistral (**-20 %** sur appels LLM, Qdrant et latence).
2. **Routage intelligent de modèle** : classifieur léger orientant salutations et questions fermées vers `ministral-8b-latest` (2,5× moins cher) (**-25 % à -35 % additionnels** sur la génération de base\*).
3. **Compression du contexte RAG** : injection des **3 meilleurs événements** après reranking (vs 5 au POC) avec plafond strict à `750` tokens input / `300` output (**-30 %** de tokens input).
4. **Synchronisation incrémentale (`updatedat`)** : seuls les événements nouveaux ou modifiés sont re-vectorisés la nuit (`~1,16 €` au 1er passage) (**-85 %** sur le coût d'embeddings batch).
5. **Garde-fous budgétaires GCP** : alertes à **50 %, 80 % et 100 %** du plafond mensuel (**220 €**) + *rate limiter* (`20 req/h/IP`) + *kill switch* Pub/Sub optionnel (**notification proactive + limitation des dérives** — les alertes seules ne coupent pas la facturation).

*\* Gain additionnel lié au routage `ministral-8b-latest`, non encore déduit de l'estimation de `~12 €/mois` calculée à 100 % sur `mistral-small-latest`.*

---

## 6. Bilan technique : défis du POC résolus pour la production

| Défi technique identifié | Diagnostic réel & Solution mise en œuvre |
| :--- | :--- |
| **1. Bruit temporel Open Agenda (`86,1 %` passées & fiches `2032`)** | Au relevé national du 17/12/2026, `334 916` fiches couvraient `-1 à +1 an` (dont `86,1 %` déjà passées) et `4 190` dépassaient `+1 an`. Solution : fenêtre chaude stricte (`aujourd'hui → +1 an`, `46 588` actifs), filtre ODSQL et archivage Parquet GCS avant purge Qdrant. |
| **2. Mélange entre événements d'un même lieu (`Q06 Vendôme`)** | Deux concerts au Minotaure présents dans le Top-5 entraînaient des mélanges de titres dans le résumé LLM. Solution : Reranker Cross-Encoder multilingue (**`BAAI/bge-reranker-v2-m3`**) suivi d'une déduplication par `event_uid` limitant le contexte à **3 événements distincts**. |
| **3. Ateliers récurrents (`Q07 Chartres` / `Q08 Châteauroux`)** | Un atelier hebdomadaire monopolisait plusieurs places du Top-5. Solution : regroupement des séances multi-dates dès le batch ETL nocturne. |
| **4. Déséquilibre territorial & normalisation des villes** | Écart fort entre le Loiret (`55,4 %` CVL), l'Indre (`5,9 %`) et Paris (`5 172` actifs dont **`71,2 %` en majuscules `PARIS`** vs `Paris`, plus variantes `CEDEX`). Solution : collecte stratifiée `/exports/parquet`, normalisation (casse, accents, CEDEX) avant Qdrant et fallback `smolagents`. |

---

## 7. Socle technique du POC ([p11-puls-events-rag](https://github.com/GodiForge/p11-puls-events-rag))

Le code source, l'index vectoriel de référence et le jeu d'évaluation du prototype initial sont disponibles dans le dépôt [**p11-puls-events-rag**](https://github.com/GodiForge/p11-puls-events-rag) :

```text
p11-puls-events-rag/
├── app_streamlit.py                      # Interface web locale de démonstration
├── src/
│   ├── config.py                         # Configuration et paramètres du pipeline
│   ├── 01_collect_openagenda.py          # Collecte filtrée sur OpenDataSoft (Centre-Val de Loire)
│   ├── 02_prepare_chunks.py              # Nettoyage HTML, déduplication et découpage en chunks
│   ├── 03_build_faiss_index.py           # Vectorisation mistral-embed (1 024D) et création de l'index Faiss
│   ├── 04_rag_pipeline.py                # Recherche Faiss, priorisation ville et génération mistral-small
│   ├── 05_generate_eval_dataset.py       # Génération du jeu de 12 questions/réponses annotées
│   └── 06_evaluate_rag.py                # Évaluation quantitative Ragas et latence
├── tests/
│   └── test_faiss_and_pipeline.py        # 6 tests unitaires et d'intégration pytest
└── data/eval/
    ├── qa_dataset.json                   # Jeu de référence annoté (12 Q/R)
    └── ragas_results.csv / .json         # Résultats d'évaluation Ragas
```

---

## 8. Portfolio Data Engineer

Retrouvez l'ensemble de mes 13 projets documentés (contextes métiers, architectures, code, tests et retours d'expérience) sur [**github.com/GodiForge**](https://github.com/GodiForge) · LinkedIn : [**linkedin.com/in/mikael-godinho**](https://www.linkedin.com/in/mikael-godinho/).

| Projet (Dépôt GitHub) | Réalisation clé & Résultats | Logiciels & Outils | Compétences & Valeur ajoutée |
| :--- | :--- | :--- | :--- |
| [p01_decouverte_formation_data_engineer](https://github.com/GodiForge/p01_decouverte_formation_data_engineer) | Diagnostic de positionnement, cartographie des compétences et planification agile | `Git`, `GitHub`, `Markdown`, `Notion / Outline` | Cadrage de parcours et structuration documentaire |
| [p02-analyse-donnees-systemes-educatifs](https://github.com/GodiForge/p02-analyse-donnees-systemes-educatifs) | Nettoyage et analyse statistique Banque Mondiale pour ciblage de marchés EdTech | `Python`, `Pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `uv` | Qualité de données, statistiques et dataviz décisionnelle |
| [p03-creation-bdd-sql-laplace-immo](https://github.com/GodiForge/p03-creation-bdd-sql-laplace-immo) | Modélisation (`MCD/MLD/MPD`), création d'une BDD relationnelle `3NF` (DVF) et prix au m² | `SQL`, `UML`, `SGBDR`, `CTE`, `Window Functions` | Architecture relationnelle et requêtage SQL avancé |
| [p04-audit-cube-olap-supersmartmarket](https://github.com/GodiForge/p04-audit-cube-olap-supersmartmarket) | Audit qualité d'un environnement BI / cube OLAP et plan de remédiation | `OLAP / BI`, `SQL`, `Data Quality`, `Gouvernance` | Audit d'architecture data et appui à la décision |
| [p05-medical-data-to-mongodb](https://github.com/GodiForge/p05-medical-data-to-mongodb) | Migration automatisée de données médicales vers MongoDB conteneurisé et sécurisé | `Python`, `MongoDB`, `Docker`, `NoSQL`, `RBAC` | Conteneurisation de flux, sécurité RBAC et runbook |
| [p06-predict-conso-seattle-energy](https://github.com/GodiForge/p06-predict-conso-seattle-energy) | Feature engineering et régression supervisée exposée via API | `Python`, `Scikit-learn`, `Pandas`, `API REST`, `Git` | Modélisation ML supervisée et exposition via API |
| [p07-nos-cites-airbnb-mongodb](https://github.com/GodiForge/p07-nos-cites-airbnb-mongodb) | Modélisation documentaire et pipelines d'agrégation NoSQL sur données Airbnb | `Python`, `MongoDB`, `Aggregation Framework` | Architecture NoSQL et requêtage analytique massif |
| [p08_green-and-coop](https://github.com/GodiForge/p08_green-and-coop) | Déploiement et validation par plans de tests d'une infrastructure de collecte multi-sources | `Python`, `Airbyte`, `Docker`, `MongoDB`, `Tests` | Intégration data de bout en bout et plans de tests |
| [p09-indutech-tickets-poc](https://github.com/GodiForge/p09-indutech-tickets-poc) | Architecture Cloud et traitement distribué / temps réel de tickets techniques | `Cloud`, `Apache Spark`, `Redpanda`, `Databricks` | Streaming temps réel, traitement distribué et Cloud |
| [p10-bottleneck-kestra-pipeline](https://github.com/GodiForge/p10-bottleneck-kestra-pipeline) | Orchestration automatisée de flux analytiques haute performance avec tests | `Kestra`, `DuckDB`, `Python`, `SQL`, `Tests auto.` | Orchestration de DAGs, analytique rapide et CI/CD |
| [p11-puls-events-rag](https://github.com/GodiForge/p11-puls-events-rag) | Chatbot culturel RAG Open Agenda (`1 496` événements, `2 020` chunks) : Hit Rate@5 `100 %`, Ragas `0,81–0,92` | `Python 3.12`, `LangChain`, `Mistral AI`, `Faiss`, `Ragas` | Pipeline RAG, embeddings 1 024D et évaluation LLM |
| [p12-sport-data-solution-poc](https://github.com/GodiForge/p12-sport-data-solution-poc) | Automatisation des pipelines d'une plateforme sportive, optimisation SQL et suivi des flux | `Kestra`, `Databricks`, `SQL`, `Python`, `Monitoring` | Pilotage d'infrastructure data et qualité continue |
| [p13_systeme_ia_du_poc_au_mvp_et_portfolio_data_engineer](https://github.com/GodiForge/p13_systeme_ia_du_poc_au_mvp_et_portfolio_data_engineer) | Design & pilotage POC vers MVP (`< 2 s` p50, Redis, `smolagents`, RGPD) : `3 450 €` Build / `~198 €/mois` OPEX | `GCP Cloud Run`, `Qdrant Cloud`, `Mistral AI`, `Redis`, `Langfuse` | Architecture IA scalable, cadrage produit et FinOps |
