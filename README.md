# Puls-Events — Du POC au MVP Scalable : Chatbot RAG Culturel

> **Projet 13 · Parcours Data Engineer (OpenClassrooms)** — Étude de design technique, architecture cloud, chiffrage FinOps et pilotage de projet visant à industrialiser le Proof of Concept (POC) de chatbot culturel RAG validé en novembre 2026 vers un **Minimum Viable Product (MVP)** scalable en production sur Google Cloud Platform.

| Indicateur clé | Valeur cible / retenue |
| :--- | :--- |
| **Durée & Cadence** | **12 semaines** (déc. 2026 – fin fév. 2027) · alternance 3 j/semaine (`36 j` ouvrés, dont `26 j/h` Must+Should + `5 j/h` buffer) |
| **Périmètre données** | Couverture nationale France entière (**~50 000 événements actifs**, **~65 000 chunks**) + recherche web temps réel |
| **Latence & SLA** | Médiane **p50 < 2,0 s** · **p95 < 3,0 s** (hors fallback web) · disponibilité **99,0 %** (7h–23h) · pics **50 req/s** |
| **Stack cible** | **GCP** (`Cloud Run`, `Memorystore Redis`, `Cloud Scheduler`, `Secret Manager`, `GCS`) · **Qdrant** · **Mistral AI** · **LangChain** · **`smolagents`** · **FastAPI** · **Langfuse** · **Ragas** |
| **Budget FinOps** | **3 450 €** en investissement initial (*Build*) · **~195 €/mois** en exploitation (*OPEX* pour 50 000 req/mois) |
| **Baseline POC (P11)** | `1 496` événements propres · `2 020` vecteurs · `6/6` tests `pytest` · ciblage ville Top-5 **100 %** · Ragas **0,81–0,92** |

* **Entreprise & Commanditaire** : Puls-Events — Jérémy (Responsable technique / Lead Tech)
* **Auteur & Rôle** : Mikaël Godinho — Data Engineer en alternance (spécialisation NLP & bases vectorielles)
* **Portfolio GitHub** : [GodiForge/Mikael-Godinho](https://github.com/GodiForge/Mikael-Godinho) (code du POC P11 : [p11-puls-events-rag](https://github.com/GodiForge/p11-puls-events-rag))

---

## 1. Contexte du projet et héritage du POC (P11)

**Puls-Events** édite une plateforme web de découverte et de suivi d'événements culturels en temps réel (concerts, expositions, spectacles vivants, ateliers, festivals) issus principalement de l'API publique **Open Agenda** (OpenDataSoft v2.1).

En novembre 2026 (Projet 11), un **POC local** (`Python 3.12`, `LangChain`, `Faiss CPU`, `Mistral AI`, `Streamlit`) a validé la faisabilité d'un moteur de recherche sémantique sans hallucination sur la région **Centre-Val de Loire** (6 départements, fenêtre glissante `< 1 an`) :
* **1 496 événements** propres indexés sur `1 500` bruts collectés (**2 020 chunks** de 650 caractères avec chevauchement de 100 et en-tête contextuel, vectorisés en **1 024 dimensions** via `mistral-embed`) ;
* **6/6 tests unitaires `pytest`** validés sur le périmètre géographique, temporel et les métadonnées (en `8,80 s`) ;
* **100 % (10/10)** de réussite sur le ciblage géographique Top-5, latence moyenne locale de **2,06 s** et coût API total inférieur à **0,15 €** ;
* **Scores Ragas** (jeu annoté de 12 Q/R dont 2 questions pièges hors zone sur Marseille et Lyon) : **0,8309** (*Faithfulness*), **0,8113** (*Answer Relevancy*), **0,8750** (*Context Recall*) et **0,9238** (*Answer Similarity*).

L'objectif du **Projet 13** est de concevoir le passage de ce prototype mono-utilisateur local vers un **MVP national scalable, sécurisé, conforme au RGPD et économiquement maîtrisé**.

### Synthèse comparative : POC (P11) vs MVP (P13)

| Dimension | POC Validation (P11 — Nov. 2026) | MVP Production (P13 — Déc. 2026) |
| :--- | :--- | :--- |
| **Périmètre & Volume** | Centre-Val de Loire uniquement (`1 496` événements, `2 020` chunks) | France entière (`~50 000` événements actifs, `~65 000` chunks) + web temps réel |
| **Base vectorielle** | `Faiss` local en RAM (`IndexFlatL2`), post-filtrage ville en Python | **Qdrant** dédié (index `HNSW`), pré-filtrage natif sur payloads, dédup récurrences + Reranker Cross-Encoder |
| **Modèles IA & Agents** | `mistral-embed` (1 024D) + `mistral-small-latest` sans accès externe | Conservation `mistral-embed` + routage `mistral-small-latest` / `ministral-8b-latest` + agent **`smolagents`** en fallback |
| **Mémoire & État** | *Stateless* (aucun historique entre deux requêtes) | Mémoire glissante (**10 tours**) dans **Memorystore Redis** avec TTL RGPD de 30 jours |
| **Interface & Déploiement** | Application locale `Streamlit` lancée en CLI | **API REST FastAPI** conteneurisée sur **GCP Cloud Run** (autoscaling, JWT Bearer, CI/CD GitHub Actions) |
| **Qualité & Observabilité** | `6` tests `pytest` locaux + évaluation Ragas ponctuelle (`12` Q/R) | Monitoring temps réel **Langfuse**, widget CSAT utilisateur et benchmark **Ragas** bloquant en CI/CD |

---

## 2. Analyse des besoins, défis techniques et KPIs

### 2.1 Exigences non fonctionnelles et contraintes de production
* **Couverture & Engagement** : couvrir l'ensemble du territoire français (~50 000 événements) et augmenter le taux de clic vers les fiches Open Agenda.
* **Performance & Disponibilité** : latence médiane **p50 < 2,0 s** et **p95 < 3,0 s** (hors fallback web), **SLA 99,0 %** sur la plage 7h–23h, tolérance aux pics jusqu'à **50 req/s** (et jusqu'à 100 requêtes parallèles via autoscaling).
* **Intégration front** : exposition d'une API REST standardisée (**FastAPI** + contrat **OpenAPI/Swagger**) consommable sans refonte du front-end existant de Puls-Events.
* **Langue & RGPD** : périmètre **français uniquement** pour le MVP ; consentement explicite (*opt-in*) avant stockage de la ville ou de l'historique conversationnel, conservation maximale de **30 jours**.

### 2.2 Réponse aux quatre défis techniques identifiés

| Défi technique | Limite constatée au POC | Solution architecturale du MVP |
| :--- | :--- | :--- |
| **1. Mémoire conversationnelle** | Chatbot *stateless* : impossible d'enchaîner des relances naturelles (*« Et le week-end prochain ? »*). | Fenêtre glissante des **10 derniers échanges** stockée dans **Memorystore (Redis)** par `session_id` (TTL 30 j), avec reformulation contextuelle de la requête avant vector search. |
| **2. Contexte géographique optimisé** | Post-filtrage heuristique en Python sur 6 départements uniquement. | Extraction automatique de la ville/département (NER léger + géolocalisation déclarative ou IP/GPS ville) et **pré-filtrage natif sur les métadonnées Qdrant** (`ville`, `departement`, rayon). |
| **3. Recherche web en temps réel** | Incapacité à répondre sur un événement très récent ou absent d'Open Agenda. | Agent IA léger **`smolagents`** (Hugging Face) couplé à **Serper API**, déclenché uniquement en **fallback** si le score Qdrant est **< 0,65** ou pour l'actualité immédiate (**< 7 jours**). |
| **4. Monitoring de performance** | Évaluation hors-ligne ponctuelle par script CLI sans suivi en production. | Observabilité temps réel via **Langfuse** (latences p50/p95, tokens, coûts, erreurs), collecte du **CSAT (1–5)** et benchmark **Ragas** automatisé à chaque déploiement. |

### 2.3 Utilisateurs cibles et cas d'usage (CU)
* **Grand public (`CU-01` à `CU-03`)** : recherche géolocalisée ciblée (*« Quels concerts de jazz gratuits à Tours ce week-end ? »*), suivi multi-tours via mémoire Redis (*« Et si je préfère une exposition la semaine prochaine ? »*) et actualité fraîche via `smolagents` (*« Un festival annoncé hier soir à Orléans ? »*).
* **Équipe Produit & Marketing (`CU-04`)** : suivi du CSAT moyen, du taux de clic sur les liens Open Agenda et des thématiques demandées par ville.
* **Équipe Tech & Data (`CU-05`)** : consommation de `POST /v1/chat` via Swagger et alertes automatiques sur la latence ou le budget API.

### 2.4 Critères de réussite mesurables (KPIs MVP)

| Indicateur clé (KPI) | Baseline POC (P11) | Cible MVP (P13) | Outil & Fréquence |
| :--- | :---: | :---: | :--- |
| **Fidélité RAG (*Faithfulness*)** | `0,8309` (12 Q/R) | **>= 0,85** (zéro hallucination) | Pipeline Ragas hebdomadaire (50 requêtes) |
| **Pertinence (*Answer Relevancy*)** | `0,8113` (12 Q/R) | **>= 0,85** | Pipeline Ragas hebdomadaire + audit manuel |
| **Ciblage géographique Top-5** | `100 %` (10/10 CVL) | **>= 98 %** (national) | Tests automatisés `pytest` + logs Qdrant |
| **Latence de réponse** | `2,06 s` (moyenne locale) | **p50 < 2,0 s** / **p95 < 3,0 s** | Traces temps réel Langfuse & Cloud Monitoring |
| **Satisfaction utilisateur (CSAT)** | Non mesurée | **>= 3,8 / 5** (`> 75 %` pouces haut) | Widget de feedback intégré aux réponses |
| **Disponibilité & Taux d'erreur** | Démo locale | **Uptime >= 99 %** / **Erreurs < 2 %** | Health checks Cloud Run + Cloud Logging |

---

## 3. Architecture technique cible et choix Cloud

### 3.1 Choix du Cloud Provider : GCP (`europe-west1`) + Mistral AI + Qdrant

Une veille comparative sur les trois principaux *hyperscalers* pour un trafic initial de 50 000 requêtes/mois montre que **Google Cloud Platform** offre le meilleur compromis opérationnel, souverain et financier :

| Critère | GCP (Retenu) | AWS | Microsoft Azure |
| :--- | :--- | :--- | :--- |
| **Conteneurs & Serverless** | **Cloud Run** : déploiement Docker direct, HTTPS/TLS natif, scale-to-zero ou `min=1`, maintenance légère. | Fargate / App Runner : robuste mais plomberie VPC, ALB et IAM plus lourde. | Container Apps : intégration Entra ID et registres plus complexe. |
| **Écosystème IA & Agents** | Partenariat natif **Hugging Face** (`smolagents`), accès **Vertex AI** et API **Mistral AI** (UE). | Amazon Bedrock, mais davantage de plomberie SDK pour les agents open source. | Très orienté Azure OpenAI / écosystème Microsoft. |
| **Base vectorielle** | Déploiement simple de **Qdrant** (`eu-west`) + **Memorystore Redis** managé. | OpenSearch Serverless onéreux (~350 $/mois plancher) ou EC2/ECS. | Azure AI Search moins flexible à faible trafic. |
| **OPEX estimé (50K req/mois)** | **~195 € / mois** (meilleur TCO) | ~245 € / mois (surcoût ALB + NAT Gateway) | ~270 € / mois (coûts fixes managés) |

**Arbitrage Qdrant vs Vertex AI Vector Search** : **Qdrant** offre un filtrage complexe natif sur les payloads (`ville`, `departement`, dates, gratuité) pendant la traversée du graphe HNSW, une exploitation légère entre 50 000 et 200 000 vecteurs et un coût fixe nettement inférieur (**~55 €/mois** contre **> 150 €/mois** sur Vertex AI). Le modèle **Mistral AI** (`mistral-embed` 1 024D + `mistral-small-latest`) est conservé pour garantir la souveraineté européenne et capitaliser sur le code validé du POC sans ré-ingénierie des prompts.

### 3.2 Schéma d'architecture de bout en bout

L'architecture sépare strictement l'**ingestion asynchrone nocturne** du **traitement conversationnel temps réel** afin qu'aucune mise à jour du catalogue Open Agenda n'impacte la latence utilisateur :

```mermaid
flowchart TB
    subgraph Batch["1. Pipeline d'ingestion et synchronisation nocturne (03h00 — Cloud Scheduler + Cloud Run Jobs)"]
        direction LR
        S["Sources Multi-Agendas (Open Agenda ODSQL + Billetteries, fenetre < 1 an)"]
        ETL["ETL, Qualite & Dedup (HTML, geocodage, dedup UID/recurrences, chunks 650/100)"]
        EMB["Vectorisation Mistral (mistral-embed, lots de 64, 1 024D, controle schema)"]
        QDR[("Qdrant Vector DB (Index HNSW + Payloads, backup quotidien GCS)")]
        S -->|"JSON brut"| ETL -->|"Chunks"| EMB -->|"Upsert + Purge"| QDR
    end

    subgraph RT["2. Architecture temps reel du chatbot MVP (API REST, Memoire, Geoloc, Agent Web & Observabilite)"]
        direction LR
        FE["Front Puls-Events (Web/Mobile, Opt-in RGPD, Ville + CSAT)"]
        API["API Gateway & FastAPI (Cloud Run autoscaling, JWT Bearer, Rate Limit, Swagger)"]
        RED[("Memorystore Redis (Memoire 10 tours TTL 30j + Cache semantique LRU 15m)")]
        ORC["Orchestrateur RAG & Agent (LangChain: Extraction ville/dates, Top-20 Qdrant, Reranker Cross-Encoder)"]
        WEB["Recherche Web Temps Reel (Agent smolagents HF + Serper API, timeout 1,8 s)"]
        LLM["Generation Mistral AI (mistral-small-latest T=0.2 / routage ministral-8b, < 2s p50)"]
        MON["Monitoring & FinOps (Langfuse traces/p95, Eval Ragas CI/CD, Secret Manager, Budget Alerts)"]

        FE -->|"POST /v1/chat"| API
        API <-->|"Session / Cache"| RED
        API -->|"Contexte"| ORC
        QDR -->|"Top-20 pre-filtre"| ORC
        ORC -->|"Si score < 0,65 ou < 7j"| WEB
        WEB -->|"Resultats filtres"| ORC
        ORC -->|"Top-3 distincts + Hist."| LLM
        LLM -->|"Traces / Couts"| MON
        API -.->|"POST /v1/feedback & DELETE history"| MON
    end
```

### 3.3 Scalabilité, modularité et sécurité RGPD

* **Indexation HNSW & Pré-filtrage natif** : le passage d'`IndexFlatL2` (Faiss en RAM) à **Qdrant HNSW** (`m=16`, `ef_construct=128`) maintient la recherche vectorielle sous **15 ms** même à **100 000 chunks** (rappel `> 98 %`), tout en appliquant les filtres géographiques, temporels et tarifaires directement lors de la traversée du graphe.
* **Déduplication & Reranking Cross-Encoder** : les séances d'un même atelier récurrent sont regroupées à l'ETL (résolvant les doublons observés sur les cas `Q07/Q08` du POC), et un reranker léger (`bge-reranker-base`) réduit les 20 candidats Qdrant aux **3 événements les plus pertinents et distincts** (éliminant les mélanges entre événements d'un même lieu comme sur `Q06 Vendôme`).
* **Autoscaling & CI/CD** : Cloud Run maintient `min=1` instance (zéro *cold start*) jusqu'à `max=10` instances à 10 requêtes parallèles (`100` req simultanées). Le code est structuré en packages Python typés Pydantic (`ingestion/`, `vectorstore/`, `rag_engine/`, `web_agent/`, `memory/`, `api/`) déployés par GitHub Actions après validation `ruff`, `mypy`, `pytest` et benchmark Ragas (bloquant si `Faithfulness < 0,83`).
* **Conformité RGPD (*Privacy-by-Design*)** :
  * recueil d'un consentement **opt-in** et stockage limité au **nom de la commune** (aucune coordonnée GPS exacte conservée) ;
  * expiration automatique **TTL 30 jours** dans Redis et anonymisation irréversible par hachage **SHA-256 + sel** des identifiants dans Langfuse (rétention 90 jours) ;
  * droit à l'effacement (Art. 17) via `DELETE /v1/users/{user_id}/history` ;
  * chiffrement **TLS 1.3** en transit, **AES-256** au repos, authentification **JWT Bearer** et centralisation des clés dans **Google Secret Manager**.

---

## 4. Plan de projet, macro backlog et gestion des risques

### 4.1 Cadence et découpage en 6 phases (12 semaines)

Sur 12 semaines à rythme alterné (3 jours/semaine = **36 jours ouvrés**), la charge du cœur MVP s'élève à **26 j/h** (`18,0 j/h` *Must-Have* + `8,0 j/h` *Should-Have*), sécurisée par un **buffer risques de 5 j/h** en S11 et **5 j/h** dédiés aux cérémonies agiles (6 sprints de 2 semaines, point hebdomadaire avec Jérémy, revues de code/PR et passation).

| Phase | Période | Activités clés | Livrables & Jalons Go / No-Go |
| :--- | :--- | :--- | :--- |
| **1. Cadrage & Setup Cloud** | S1–S2 (`5 j/h`) | Architecture, projets GCP (`dev/staging/prod`), Secret Manager, CI/CD, déploiement Qdrant | Infra IaC + Repo structuré · **J1 Design (fin S2)** |
| **2. Pipeline ETL & RAG Core** | S3–S5 (`7 j/h`) | Collecte Open Agenda nationale, dédup récurrences, index Qdrant HNSW, Reranker, FastAPI v1 | Job Cloud Run + Qdrant peuplé + API `/chat` · **J2 Alpha (fin S5)** |
| **3. Mémoire, Géoloc & Web** | S6–S8 (`7 j/h`) | Mémoire Redis (10 tours), pré-filtrage géo natif, agent `smolagents` + Serper API | Chatbot MVP v2 complet · **J3 Bêta (fin S8)** |
| **4. Monitoring & RGPD** | S9–S10 (`4 j/h`) | Déploiement Langfuse, hash SHA-256, endpoint `DELETE` droit à l'oubli, opt-in | Dashboard Langfuse + audit RGPD & JWT |
| **5. Charge & Optimisation** | S11 (`3 j/h + 5 j buf.`) | Tests Locust (50 req/s), cache sémantique Redis, tuning prompt/reranking, Ragas (50 Q/R) | Rapport de performance & benchmark Ragas |
| **6. Mise en Prod & Doc** | S12 (`3 j/h`) | Déploiement Prod, bascule DNS/API Gateway, runbook exploitation et passation | MVP en production + doc · **J4 Prod (fin S12)** |

### 4.2 Macro backlog priorisé (MoSCoW)

| Priorité | User Stories | Charge | Périmètre fonctionnel |
| :--- | :--- | :---: | :--- |
| **MUST-HAVE** | `US-01` à `US-07` | **18,0 j/h** | Infra GCP & CI/CD (`3 j`), ETL batch national (`3 j`), Qdrant HNSW + snapshots GCS (`3 j`), Moteur RAG + Reranker (`3 j`), API FastAPI + JWT (`2 j`), Mémoire Redis 10 tours (`2,5 j`), Pré-filtrage géolocalisé (`1,5 j`). |
| **SHOULD-HAVE** | `US-08` à `US-10` | **8,0 j/h** | Agent web `smolagents` + Serper en fallback (`3,5 j`), Observabilité Langfuse + SHA-256 + alertes GCP (`2,5 j`), RGPD `DELETE /history` + cache sémantique Redis + Ragas CI (`2 j`). |
| **COULD-HAVE** | `US-11` à `US-12` | `5,0 j/h` | Endpoint `POST /v1/feedback` CSAT + widget démo (`2 j`), connecteur multi-sources billetteries / offices de tourisme (`3 j`). |
| **WON'T-HAVE** | `US-13` | Hors MVP | Support multilingue (EN/ES), recommandation vocale, réservation/paiement intégré (reportés V2). |

### 4.3 Principaux risques et plans de mitigation

| ID | Risque | Crit. | Prévention & Mitigation |
| :---: | :--- | :---: | :--- |
| **R1** | Latence > 3 s en pic ou lors d'un appel web | **6 · Élevée** | Cache sémantique Redis (TTL 15 min, ~20 % des requêtes), streaming SSE et timeout strict de `1,8 s` sur `smolagents`. |
| **R2** | Hallucination / mélange d'événements d'un même lieu | **6 · Élevée** | Reranker Cross-Encoder limité aux 3 meilleurs événements distincts, dédup des récurrences et Ragas hebdomadaire. |
| **R3** | Perte ou corruption d'index au redémarrage | **6 · Élevée** | Remplacement de Faiss en RAM par Qdrant sur disque SSD persistant + snapshots quotidiens vers GCS. |
| **R4** | Quota ou panne de l'API de recherche web | **4 · Moyenne** | Déclenchement conditionnel uniquement si score `< 0,65`, plafond à 10 % du trafic et mode dégradé sur Qdrant seul. |
| **R5** | Dépassement budget Mistral AI ou GCP | **4 · Moyenne** | Alertes GCP (50/80/100 %), plafond input 750 tokens et routage vers `ministral-8b-latest` pour requêtes simples. |
| **R6** | Données Open Agenda bruitées (ex. fiches fictives 2032) ou biais territorial | **4 · Moyenne** | Filtre serveur ODSQL éprouvé au POC, validateur de schéma bloquant, collecte stratifiée par département + fallback web. |
| **R7** | Retard planning lié au rythme d'alternance | **4 · Moyenne** | Buffer de `5 j/h` en S11 et possibilité de geler les *Could-Have* (`US-11`/`US-12`). |
| **R8** | Non-conformité RGPD (géoloc / historiques) | **3 · Faible** | Stockage limité à la ville, consentement opt-in, TTL Redis 30 j et hash SHA-256 dans Langfuse. |

---

## 5. Estimation des coûts FinOps (Build & OPEX)

### 5.1 Investissement initial (BUILD) : **3 450 €**

| Poste de dépense (Build) | Détail | Total estimé |
| :--- | :--- | :---: |
| **Ressources humaines (Alternant)** | 3 mois d'alternance Data Engineer (coût chargé entreprise après aides : ~1 050 €/mois) | **3 150 €** |
| **Setup Cloud & Environnements** | Environnements GCP (`dev`, `staging`, `prod`), Artifact Registry, tests de charge, stockage | **140 €** |
| **Indexation initiale & Tests IA** | Vectorisation catalogue national (~65 000 chunks `mistral-embed`) + benchmarks Ragas | **60 €** |
| **Accompagnement DPO / Sécurité** | Audit interne de conformité RGPD et validation contrat API (0,5 j/h interne) | **100 €** |

### 5.2 Coût d'exploitation mensuel (OPEX)

Modélisation basée sur **1 000 utilisateurs actifs/mois** (**50 000 req/mois**, 750 tokens input / 300 tokens output, 20 % de cache hit Redis) avec projection à **10×** (**500 000 req/mois**) :

| Service / Composant | Dimensionnement & Hypothèses | OPEX MVP (50K req/m) | Scale x10 (500K req/m) |
| :--- | :--- | :---: | :---: |
| **Mistral AI — Génération** | `mistral-small-latest` (40K req effectives après 20 % cache) | **~13 €** | ~130 € |
| **Mistral AI — Embeddings** | `mistral-embed` (50K req + ~5 000 nouveaux chunks/mois) | **~3 €** | ~25 € |
| **GCP Cloud Run (API + Reranker)** | 1 instance active (2 vCPU, 4 Go RAM) + autoscaling en pointe | **~58 €** | ~320 € |
| **Qdrant Vector DB (`eu-west`)** | Instance dédiée 2 vCPU / 4 Go RAM / 20 Go SSD + snapshots GCS | **~55 €** | ~240 € |
| **GCP Memorystore (Redis)** | Instance Basic 1 Go (mémoire 10 tours + cache LRU 15 min) | **~34 €** | ~95 € |
| **Agent Web (Serper API)** | Fallback sur ~10 % des requêtes (5 000 recherches/mois) | **~5 €** | ~50 € |
| **Langfuse + Cloud Logging/Secrets** | Cloud Run 0,5 vCPU + Cloud SQL micro + logs + Secret Manager | **~27 €** | ~110 € |
| **TOTAL OPEX MENSUEL** | — | **~195 € / mois** | **~970 € / mois** |

### 5.3 Cinq leviers d'optimisation FinOps intégrés
1. **Cache sémantique Redis (TTL 15 min)** : absorbe les requêtes récurrentes par ville/week-end (**-20 %** sur les appels LLM et la latence).
2. **Routage intelligent de modèle** : classifieur léger orientant salutations et questions fermées vers `ministral-8b-latest` (2,5× moins cher) (**-25 % à -35 %** sur la facture tokens).
3. **Compression du contexte RAG** : injection des **3 meilleurs événements** après reranking (vs 5 au POC) avec plafond à 750 tokens input (**-30 %** de tokens en entrée).
4. **Synchronisation incrémentale (`updatedat`)** : seuls les événements créés ou modifiés sont re-vectorisés la nuit (**-85 %** sur les coûts d'embeddings).
5. **Garde-fous budgétaires GCP** : alertes à **50 %, 80 % et 100 %** d'un plafond fixé à **220 €/mois** et *rate limiting* à 20 req/h par utilisateur/IP.

---

## 6. Organisation du dépôt et portfolio Data Engineer

### 6.1 Structure des documents du projet

```text
p13_systeme_ia_du_poc_au_mvp_et_portfolio_data_engineer/
├── README.md                                                     # Synthèse de l'étude de design et pilotage P13
├── data/
│   └── Rapport+de+gestion+de+projet.docx                         # Template de référence du rapport de gestion de projet
└── docs/
    ├── Godinho_Mikael_1_rapport gestion projet_122026.docx       # Livrable principal P13 (étude complète, architecture, FinOps, backlog)
    ├── P13_Mission.docx                                          # Brief de mission Puls-Events
    ├── P13_Livrables et soutenance.docx                          # Attendus des livrables et soutenance
    └── issus_du_p11/                                             # Archives complètes du POC P11 (code, tests, éval, rapports)
        ├── Godinho_Mikael_1_readme_112026.md                     # Documentation d'exécution du POC P11
        ├── Godinho_Mikael_4_rapport_technique_112026.docx        # Rapport technique détaillé du POC
        ├── Godinho_Mikael_5_presentation_112026.pptx             # Support de présentation du POC
        ├── Godinho_Mikael_6_lien_github_112026.url               # Lien vers le dépôt GitHub du POC
        ├── Godinho_Mikael_2_gestion_112026/                      # requirements.txt, .env.example, .gitignore
        └── Godinho_Mikael_3_scripts_112026/                      # Pipeline Python (src/), tests pytest, app Streamlit, index Faiss & Ragas
```

* Lire le livrable complet : [Godinho_Mikael_1_rapport gestion projet_122026.docx](docs/Godinho_Mikael_1_rapport%20gestion%20projet_122026.docx)
* Consulter la documentation du POC P11 : [Godinho_Mikael_1_readme_112026.md](docs/issus_du_p11/Godinho_Mikael_1_readme_112026.md) & [Godinho_Mikael_4_rapport_technique_112026.docx](docs/issus_du_p11/Godinho_Mikael_4_rapport_technique_112026.docx)

### 6.2 Portfolio Data Engineer ([GodiForge/Mikael-Godinho](https://github.com/GodiForge/Mikael-Godinho))

| Projet | Problématique & Contexte | Outils & Architecture | Résultats & Valeur ajoutée |
| :--- | :--- | :--- | :--- |
| **P13 — Puls-Events MVP** | Industrialisation d'un chatbot culturel RAG à l'échelle nationale (mémoire, géoloc, agent web, FinOps) | GCP Cloud Run, Qdrant, Mistral AI, LangChain, `smolagents`, Redis, FastAPI, Langfuse, Ragas | Architecture serverless scalable (`< 2 s` p50), OPEX maîtrisé (`~195 €/mois`), conformité RGPD |
| **[P11 — Puls-Events POC](https://github.com/GodiForge/p11-puls-events-rag)** | Validation d'un assistant culturel sur données Open Agenda (Centre-Val de Loire) | Python 3.12, OpenDataSoft API, LangChain, Faiss (1 024D), Mistral AI, `pytest`, Ragas, Streamlit | `1 496` événements (`2 020` chunks), `6/6` tests `pytest`, Hit Rate@5 `100 %`, Ragas `0,81–0,92`, coût `< 0,15 €` |
| **[P04 — SuperSmartMarket](https://github.com/GodiForge/p04-audit-cube-olap-supersmartmarket)** | Audit de la fiabilité d'un environnement décisionnel et d'un cube multidimensionnel OLAP | Modélisation OLAP / BI, SQL analytique, Data Quality, gouvernance | Détection complète des anomalies d'agrégation, doublons et ruptures d'intégrité ; plan de remédiation |
| **[P03 — Laplace Immo](https://github.com/GodiForge/p03-creation-bdd-sql-laplace-immo)** | Création d'une base relationnelle normalisée à partir des données foncières publiques (DVF) | SQL, MCD / MLD / MPD, normalisation 3NF, CTE, fonctions de fenêtrage | Schéma intègre et performant pour l'extraction instantanée des prix au m² et dynamiques territoriales |
| **[P02 — Systèmes Éducatifs](https://github.com/GodiForge/p02-analyse-donnees-systemes-educatifs)** | Étude de marché internationale sur données Banque Mondiale pour une EdTech | Python, Pandas, NumPy, Matplotlib, Seaborn, séries temporelles, scoring statistique | Sélection argumentée des marchés cibles via indicateurs composites et visualisations décisionnelles |
