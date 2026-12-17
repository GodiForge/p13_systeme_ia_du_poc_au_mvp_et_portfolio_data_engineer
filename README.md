# Puls-Events — Du POC au MVP Scalable : Chatbot RAG Culturel

> **Projet 13 · Étude de design technique & Pilotage Data / IA · Puls-Events** — Industrialisation du moteur de recherche sémantique et de recommandation culturelle RAG (Open Agenda) validé lors du POC de novembre 2026 vers un service API REST haute disponibilité, géolocalisé, doté d'une mémoire conversationnelle, d'une recherche web temps réel (`smolagents`) et d'une observabilité continue sur Google Cloud Platform.

| Indicateur clé | Valeur cible / retenue |
| :--- | :--- |
| **Durée & Cadence** | **12 semaines** (déc. 2026 – fin fév. 2027) · alternance 3 j/semaine (`36 j` ouvrés, dont `26 j/h` Must+Should + `5 j/h` buffer) |
| **Périmètre données** | France entière : **46 588 événements actifs** relevés au 17/12/2026 (`~62 900` chunks, calibrés à **~50 000 / ~65 000**) + archive froide GCS + web temps réel |
| **Latence & SLA** | Médiane **p50 < 2,0 s** · **p95 < 3,0 s** (hors fallback web) · disponibilité **99,0 %** (7h–23h) · pics **50 req/s** |
| **Stack cible** | **GCP** (`Cloud Run`, `Memorystore Redis`, `Cloud Scheduler`, `Secret Manager`, `GCS`) · **Qdrant** · **Mistral AI** · **LangChain** · **`smolagents`** · **FastAPI** · **Langfuse** · **Ragas** |
| **Budget FinOps** | **3 450 €** en investissement initial (*Build*) · **~195 €/mois** en exploitation (*OPEX* pour 50 000 req/mois ; **~970 €/mois** à ×10) |
| **Baseline POC (P11)** | `1 496` événements propres · `2 020` vecteurs · `6/6` tests `pytest` · ciblage ville Top-5 **100 %** · Ragas **0,81–0,92** |

* **Entreprise & Commanditaire** : Puls-Events — Jérémy (Responsable technique / Lead Tech)
* **Auteur & Rôle** : Mikaël Godinho — Data Engineer (spécialisation NLP & bases vectorielles)
* **Portfolio & Réseaux** : [GitHub GodiForge](https://github.com/GodiForge) · [Portfolio Mikael-Godinho](https://github.com/GodiForge/Mikael-Godinho) · [LinkedIn](https://www.linkedin.com/in/mikael-godinho) · Code POC : [p11-puls-events-rag](https://github.com/GodiForge/p11-puls-events-rag)

---

## 1. Contexte du projet et héritage du POC (P11)

**Puls-Events** édite une plateforme web dédiée à la découverte et au suivi d'événements culturels en temps réel (concerts, expositions, spectacles vivants, ateliers, festivals) collectés principalement depuis l'API publique **Open Agenda** (OpenDataSoft v2.1).

En novembre 2026 (Projet 11), un **POC local** (`Python 3.12`, `LangChain`, `Faiss CPU`, `Mistral AI`, `Streamlit`) a validé la faisabilité d'un moteur de recherche sémantique sans hallucination sur la région **Centre-Val de Loire** (6 départements, fenêtre glissante `< 1 an`) :

* **1 496 événements** propres indexés sur `1 500` bruts collectés (**2 020 chunks** de 650 caractères avec chevauchement de 100 et en-tête contextuel, vectorisés en **1 024 dimensions** via `mistral-embed`) ;
* **6/6 tests unitaires `pytest`** validés sur le périmètre géographique, temporel et les métadonnées (en `8,80 s`) ;
* **100 % (10/10)** de réussite sur le ciblage géographique Top-5, latence moyenne locale de **2,06 s** et coût API total inférieur à **0,15 €** ;
* **Scores Ragas** (jeu annoté de 12 Q/R dont 2 questions pièges hors zone sur Marseille et Lyon) : **0,8309** (*Faithfulness*), **0,8113** (*Answer Relevancy*), **0,8750** (*Context Recall*) et **0,9238** (*Answer Similarity*).

L'objectif du **Projet 13** est de concevoir et piloter l'industrialisation de ce prototype mono-utilisateur vers un **MVP national scalable, sécurisé, conforme au RGPD et économiquement maîtrisé**.

### Synthèse comparative : POC (P11) vs MVP (P13)

| Dimension | POC Validation (Nov. 2026) | MVP Production (Déc. 2026) |
| :--- | :--- | :--- |
| **Périmètre & Volume** | Centre-Val de Loire uniquement (`1 496` événements, `2 020` chunks) | France entière (**46 588** actifs relevés au 17/12/2026, `~62 900` chunks ; calibrés à **~50 000 / ~65 000**) + archive froide GCS + web temps réel |
| **Base vectorielle** | `Faiss` local en RAM (`IndexFlatL2`), post-filtrage ville en Python | **Qdrant** dédié (index `HNSW`), pré-filtrage natif sur payloads, dédup récurrences + Reranker Cross-Encoder |
| **Modèles IA & Agents** | `mistral-embed` (1 024D) + `mistral-small-latest` sans accès externe | Conservation `mistral-embed` + routage `mistral-small-latest` / `ministral-8b-latest` + agent **`smolagents`** en fallback |
| **Mémoire & État** | *Stateless* (aucun historique entre deux requêtes) | Mémoire glissante (**10 tours**) dans **Memorystore Redis** avec TTL RGPD de 30 jours |
| **Interface & Déploiement** | Application locale `Streamlit` lancée en CLI | **API REST FastAPI** conteneurisée sur **GCP Cloud Run** (autoscaling, JWT Bearer, CI/CD GitHub Actions) |
| **Qualité & Observabilité** | `6` tests `pytest` locaux + évaluation Ragas ponctuelle (`12` Q/R) | Monitoring temps réel **Langfuse**, widget CSAT utilisateur et benchmark **Ragas** automatisé en CI/CD |

---

## 2. Analyse des besoins, défis techniques et KPIs

### 2.1 Exigences non fonctionnelles et contraintes de production

* **Couverture nationale & Engagement** : couvrir l'ensemble du territoire français (**46 588 événements actifs** mesurés au 17/12/2026 sur la fenêtre `aujourd'hui -> +1 an`, dont `8 644` en Île-de-France et `5 172` à Paris, calibrés à `~50 000` événements / `~65 000` chunks avec le ratio POC de `1,35` chunk/événement) et augmenter le taux de clic vers les fiches Open Agenda.
* **Performance & Disponibilité** : latence médiane **p50 < 2,0 s** et **p95 < 3,0 s** (hors déclenchement de la recherche web externe), **SLA 99,0 %** sur la plage 7h–23h, pics jusqu'à **50 req/s** (capacité de 100 requêtes parallèles via autoscaling).
* **Intégration API REST** : exposition d'une API standardisée (**FastAPI** + contrat **OpenAPI/Swagger**) consommable par le front-end existant de Puls-Events sans refonte applicative.
* **Langue & RGPD** : interface et compréhension en **français uniquement** pour le MVP ; consentement explicite (*opt-in*) avant stockage de la commune ou de l'historique conversationnel, conservation maximale de **30 jours**.

### 2.2 Réponse aux quatre défis fonctionnels identifiés

| Défi fonctionnel | Limite constatée au POC (P11) | Réponse architecturale apportée au MVP (P13) |
| :--- | :--- | :--- |
| **1. Mémoire conversationnelle** | Chatbot *stateless* : impossible d'enchaîner des relances naturelles (*« Et le week-end prochain ? »*, *« Plutôt gratuit »*). | Fenêtre glissante des **10 derniers échanges** stockée dans **Memorystore (Redis)** par `session_id` (TTL 30 j), avec réécriture contextuelle de la requête avant recherche vectorielle. |
| **2. Contexte géographique optimisé** | Priorisation heuristique en post-traitement Python sur les 6 départements du Centre-Val de Loire. | Extraction automatique de la ville/département (NER léger + géolocalisation déclarative ou IP/GPS ville) et **pré-filtrage natif sur les métadonnées Qdrant** (`ville`, `departement`, rayon). |
| **3. Recherche web en temps réel** | Incapacité à répondre sur un événement absent d'Open Agenda ou publié très récemment. | Agent IA léger **`smolagents`** (Hugging Face) couplé à **Serper API**, déclenché uniquement en **fallback** lorsque le score Qdrant est **< 0,65** ou pour l'actualité immédiate (**< 7 jours**). |
| **4. Monitoring de performance** | Évaluation ponctuelle hors-ligne via script CLI (`06_evaluate_rag.py` avec Ragas) sans suivi en production. | Observabilité temps réel via **Langfuse** (latences p50/p95, tokens, coûts, traces d'erreurs), widget de feedback **CSAT (1 à 5)** et benchmark **Ragas** automatique à chaque mise en production. |

### 2.3 Utilisateurs cibles et cas d'usage (CU)

* **Grand public (`CU-01` à `CU-03`)** : recherche géolocalisée ciblée (*« Quels concerts de jazz gratuits ont lieu à Tours ce week-end ? »*), suivi multi-tours via mémoire Redis (*« Et si je préfère une exposition la semaine prochaine ? »*) et actualité fraîche via `smolagents` (*« Y a-t-il un festival annoncé hier soir à Orléans ? »*).
* **Équipe Produit & Marketing (`CU-04`)** : suivi du score CSAT moyen, du taux de clic sur les liens Open Agenda et des thématiques les plus demandées par ville.
* **Équipe Tech & Data (`CU-05`)** : consommation de l'endpoint sécurisé `POST /v1/chat` via Swagger et alertes automatiques en cas de dérive de latence ou de budget API.

### 2.4 Critères de réussite mesurables (KPIs MVP)

| Indicateur clé (KPI) | Baseline POC (P11) | Cible MVP (P13) | Outil & Fréquence de mesure |
| :--- | :---: | :---: | :--- |
| **Fidélité RAG (*Faithfulness*)** | `0,8309` (sur 12 Q/R) | **>= 0,85** (zéro hallucination) | Pipeline Ragas hebdomadaire (50 requêtes) |
| **Pertinence (*Answer Relevancy*)** | `0,8113` (sur 12 Q/R) | **>= 0,85** | Pipeline Ragas hebdomadaire + audit manuel |
| **Ciblage géographique Top-5** | `100 %` (10/10 CVL) | **>= 98 %** (échelle nationale) | Tests automatisés `pytest` + logs Qdrant |
| **Latence de réponse** | `2,06 s` (moyenne locale) | **p50 < 2,0 s** \| **p95 < 3,0 s** | Traces temps réel Langfuse & Cloud Monitoring |
| **Satisfaction utilisateur (CSAT)** | Non mesurée | **>= 3,8 / 5** (`> 75 %` pouces haut) | Widget de feedback intégré à la réponse chat |
| **Disponibilité & Taux d'erreur** | Démo locale ponctuelle | **Uptime >= 99 %** \| **Erreurs < 2 %** | Health checks Cloud Run + alertes Cloud Logging |

---

## 3. Architecture technique cible et choix Cloud

### 3.1 Veille technique et choix du Cloud Provider : GCP (`europe-west1`) + Mistral AI + Qdrant

Une veille comparative sur les trois principaux *hyperscalers* pour un trafic MVP de 50 000 requêtes/mois montre que **Google Cloud Platform** offre le meilleur compromis opérationnel, souverain et financier :

| Critère d'évaluation | Google Cloud Platform (Retenu) | Amazon Web Services (AWS) | Microsoft Azure |
| :--- | :--- | :--- | :--- |
| **Serverless & Conteneurs** | **Cloud Run** : déploiement Docker direct, HTTPS/TLS natif, scale-to-zero ou `min=1`, concurrence par conteneur. **[OPTIMAL]** | Fargate / App Runner : robuste mais configuration réseau (VPC, ALB, IAM) plus lourde en alternance. | Container Apps : bonnes performances mais intégration Entra ID et registres plus complexe. |
| **Écosystème IA & Agents** | Partenariat natif **Hugging Face** (`smolagents`), accès direct **Vertex AI** et API **Mistral AI** (UE). **[OPTIMAL]** | Amazon Bedrock (supporte Mistral), mais davantage de plomberie SDK pour les agents open source. | Très orienté Microsoft / Azure OpenAI (moins aligné avec la stack Python open source). |
| **Base Vectorielle & Persistance** | Déploiement aisé de **Qdrant** (`eu-west`) + **Memorystore Redis** managé. | OpenSearch Serverless (plancher élevé ~350 \$/mois) ou EC2/ECS + Qdrant. | Azure AI Search (tarification par unités peu flexible au démarrage). |
| **OPEX mensuel estimé (50K req)** | **~195 € / mois** (crédits démarrage + facturation à la seconde) **[MEILLEUR TCO]** | ~245 € / mois (surcoût ALB + NAT Gateway) | ~270 € / mois (coût fixe plus élevé des instances managées) |
| **Courbe d'apprentissage** | Très rapide : CLI `gcloud` intuitive, logs centralisés immédiats. | Courbe plus raide (gestion fine IAM et VPC). | Moyenne (interface portail dense, couplage Microsoft). |

**Arbitrage Qdrant vs Vertex AI Vector Search** : **Qdrant** offre un filtrage complexe natif sur les payloads (`ville`, `departement`, `date_debut`, `date_fin`, `is_free`) pendant la traversée du graphe HNSW, une mise en œuvre légère pour `50 000` à `200 000` vecteurs et un coût fixe nettement inférieur (**~55 €/mois** contre **> 150 €/mois** sur Vertex AI). Les modèles **Mistral AI** (`mistral-embed` 1 024D + `mistral-small-latest`) sont conservés pour la souveraineté européenne (RGPD) et la capitalisation directe sur le code du POC sans ré-ingénierie des prompts.

### 3.2 Schéma d'architecture de bout en bout

L'architecture sépare strictement l'**ingestion asynchrone nocturne** (`Cloud Scheduler` + `Cloud Run Jobs`) du **traitement conversationnel temps réel** afin qu'aucune mise à jour du catalogue Open Agenda n'impacte la latence utilisateur :

```mermaid
flowchart LR
    subgraph Batch["1 · Pipeline d'ingestion nocturne (03h00 · Cloud Scheduler + Cloud Run Jobs)"]
        direction LR
        ETL["1. Collecte & ETL Qualite\n/exports/parquet + sync updatedat\nDedup UID/recurrences · Chunks 650/100 + geo"]
        EMB["2. Vectorisation Mistral\nAPI mistral-embed (1 024D)\nLots de 64 chunks + retry · Schema check"]
        QDR[("3. Qdrant Vector DB\nIndex HNSW (europe-west)\n~65 000 chunks · Payloads filtres")]
        BKP["4. Backup & Gouvernance\nSnapshots quotidiens & Parquet GCS\nSecret Manager · Disque SSD haute dispo"]
        ETL -->|"Chunks"| EMB -->|"Upsert"| QDR -->|"Backup / Archive"| BKP
    end
```

```mermaid
flowchart LR
    subgraph RT["2 · Architecture temps reel du chatbot MVP (API REST, Memoire, Agent & Observabilite)"]
        direction LR
        FE["Front Puls-Events\nWidget Web/Mobile\nOpt-in RGPD · Ville · CSAT (1-5)"]
        API["API Gateway & FastAPI\nGCP Cloud Run (autoscaling)\nJWT Bearer · RateLimit · /chat /history"]
        RED[("Memoire & Cache Redis\nGCP Memorystore (1 Go)\n10 tours (TTL 30j) · Cache LRU 15m")]
        ORC["Orchestrateur RAG & Agent\nLangChain + Reranker Cross-Encoder\nPre-filtre Qdrant Top-20 -> Top-3"]
        QDR2[("Qdrant HNSW")]
        WEB["Recherche Web Temps Reel\nAgent smolagents (HF) + Serper API\nActu < 7j · timeout 1,8 s"]
        LLM["Generation Mistral AI\nmistral-small / ministral-8b\nPrompt strict + date · < 2 s p50"]
        MON["Monitoring & FinOps\nLangfuse (p50/p95) · Ragas CI/CD\nBudget Alerts GCP (50/80/100 %)"]
        SEC["Securite & Conformite RGPD\nMinimisation (ville seule) · TTL 30j\nHash SHA-256 & DELETE /history"]

        FE -->|"POST /v1/chat"| API
        API <-->|"Session / Cache"| RED
        API -->|"Requete"| ORC
        QDR2 -->|"Top-K filtre"| ORC
        ORC <-->|"Si score < 0,65"| WEB
        ORC -->|"Top-3 + Hist."| LLM
        LLM -->|"Traces / Couts"| MON
        API -.->|"Opt-in / Purge"| SEC
    end
```

### 3.3 Détail des couches, scalabilité et conformité RGPD

* **Initialisation `/exports/parquet` & synchronisation différentielle** : l'API `/records` étant plafonnée à `10 000` résultats, l'initialisation nationale passe par `/exports/parquet`, suivie chaque nuit à 03h00 d'une synchronisation différentielle sur `updatedat`. Le pipeline applique une **séparation chaud/froid** : upsert des événements actifs (`aujourd'hui -> +1 an`) dans **Qdrant**, et archivage Parquet sur **GCS** avant purge des fiches expirées.
* **Indexation HNSW & Pré-filtrage natif** : le passage d'`IndexFlatL2` (Faiss en RAM) à **Qdrant HNSW** (`m=16`, `ef_construct=128`) garantit une recherche vectorielle **< 15 ms** jusqu'à `100 000` chunks (rappel `> 98 %`), avec filtrage natif sur `ville`, `departement`, `date_debut`, `date_fin` et `is_free` après normalisation casse/accents/CEDEX.
* **Déduplication & Reranking Cross-Encoder** : les séances d'un même atelier récurrent sont regroupées à l'ETL, et un reranker (`bge-reranker-base`) réduit les 20 candidats Qdrant aux **3 événements les plus pertinents et distincts**.
* **Modularité, Autoscaling & CI/CD** : architecture en packages Python typés Pydantic (`ingestion/`, `vectorstore/`, `rag_engine/`, `web_agent/`, `memory/`, `api/`). Cloud Run scale de `min=1` (zéro *cold start*) à `max=10` conteneurs (10 req parallèles/conteneur = `100` req simultanées). GitHub Actions exécute `ruff`, `mypy`, `pytest` et un benchmark **Ragas** sur 25 Q/R (bloquant si `Faithfulness < 0,83`).
* **Conformité RGPD (*Privacy-by-Design*)** :
  * recueil d'un consentement **opt-in** et stockage limité au **nom de la commune** (aucune coordonnée GPS exacte conservée) ;
  * expiration automatique **TTL 30 jours** dans Redis et anonymisation irréversible **SHA-256 + sel** des identifiants dans Langfuse (rétention 90 jours) ;
  * droit à l'effacement (Art. 17) via `DELETE /v1/users/{user_id}/history` ;
  * authentification **JWT Bearer** avec rotation, chiffrement **TLS 1.3** / **AES-256** et centralisation des secrets dans **Google Secret Manager**.

---

## 4. Plan de projet, macro backlog et gestion des risques

### 4.1 Cadence, phases et jalons Go / No-Go (12 semaines)

Sur 12 semaines en alternance (3 jours/semaine = **36 jours ouvrés**), le cœur MVP représente **26,0 j/h** (`18,0 j/h` *Must-Have* + `8,0 j/h` *Should-Have*), complétés par un **buffer risques de 5,0 j/h** en S11 et **5,0 j** pour les cérémonies agiles (6 sprints de 2 semaines, point hebdomadaire de 30 min avec Jérémy sur GitHub Projects, revues de code/PR et passation).

| Phase | Période | Activités principales | Livrables & Jalons Go / No-Go |
| :--- | :--- | :--- | :--- |
| **1. Cadrage & Setup Cloud** | S1–S2 (`5 j/h`) | Validation design, projets GCP (`dev/staging/prod`), Secret Manager, CI/CD GitHub Actions, Qdrant | Infra IaC + Repo structuré · **J1 : Design (fin S2)** |
| **2. Pipeline ETL & RAG Core** | S3–S5 (`7 j/h`) | Refonte collecte `/exports/parquet`, normalisation casse/CEDEX, dédup, HNSW, Reranker, FastAPI v1 | Job Cloud Run + Qdrant peuplé + API `/chat` · **J2 : Alpha (fin S5)** |
| **3. Mémoire, Géoloc & Web** | S6–S8 (`7 j/h`) | Mémoire Redis (10 tours), filtrage géo-métadonnées natif, agent `smolagents` + Serper API | Chatbot MVP v2 complet · **J3 : Bêta (fin S8)** |
| **4. Monitoring & RGPD** | S9–S10 (`4 j/h`) | Déploiement Langfuse, anonymisation SHA-256, endpoint `DELETE`, bandeau opt-in | Dashboard Langfuse + Registre RGPD & tests JWT |
| **5. Charge & Optimisation** | S11 (`3 j/h + buf.`) | Tests Locust (`50 req/s`), cache sémantique Redis, tuning prompt/reranking, Ragas (`50 Q/R`) | Rapport de performance & benchmark Ragas |
| **6. Mise en Prod & Doc** | S12 (`3 j/h`) | Déploiement Production, bascule DNS/API Gateway, runbook et transfert de compétences | MVP en prod + Runbook · **J4 : Prod (fin S12)** |

### 4.2 Macro backlog priorisé (MoSCoW)

| Priorité | User Stories | Charge | Périmètre fonctionnel |
| :--- | :--- | :---: | :--- |
| **MUST-HAVE** | `US-01` à `US-07` | **18,0 j/h** | Infra GCP & CI/CD (`3,0 j`), Collecteur `/exports/parquet` + sync + norm. casse/CEDEX + GCS (`3,0 j`), Qdrant HNSW + snapshots (`3,0 j`), Moteur RAG + Reranker (`3,0 j`), API FastAPI + JWT (`2,0 j`), Mémoire Redis 10 tours (`2,5 j`), Pré-filtrage géolocalisé (`1,5 j`). |
| **SHOULD-HAVE** | `US-08` à `US-10` | **8,0 j/h** | Agent web `smolagents` + Serper en fallback (`3,5 j`), Observabilité Langfuse + SHA-256 + alertes GCP (`2,5 j`), RGPD `DELETE /v1/users/{id}/history` + cache Redis 15 min + Ragas CI (`2,0 j`). |
| **COULD-HAVE** | `US-11` à `US-12` | `5,0 j/h` | Endpoint `POST /v1/feedback` CSAT + widget démo (`2,0 j`), connecteur multi-sources billetteries / offices de tourisme (`3,0 j`). |
| **WON'T-HAVE** | `US-13` | Hors MVP | Support multilingue (EN/ES), recommandation vocale, réservation/paiement intégré de billets (reportés V2). |

### 4.3 Registre des risques et plan de mitigation (Criticité = P × I)

Les 3 risques critiques (score `6`) font l'objet de mesures architecturales préventives dès la Phase 1 :

| ID | Risque | Crit. | Stratégie de prévention et plan de mitigation |
| :---: | :--- | :---: | :--- |
| **R1** | Latence > 3 s en pic de charge ou appel web | **6 · Élevée** | Cache sémantique Redis (TTL 15 min, ~20 % des requêtes), streaming SSE et timeout strict `1,8 s` sur `smolagents`. |
| **R2** | Hallucination ou mélange d'un même lieu (cas Q06) | **6 · Élevée** | Reranker Cross-Encoder limité aux 3 meilleurs événements distincts, dédup des récurrences et Ragas hebdomadaire. |
| **R3** | Perte ou corruption d'index au redémarrage | **6 · Élevée** | Remplacement de Faiss en RAM par Qdrant sur SSD persistant + snapshots quotidiens automatisés vers GCS. |
| **R4** | Indisponibilité / quota API recherche web | **4 · Moyenne** | Déclenchement conditionnel si score `< 0,65`, plafond `10 %` du trafic et repli gracieux sur la base vectorielle seule. |
| **R5** | Dépassement budget Mistral AI ou GCP | **4 · Moyenne** | Alertes GCP à 50 / 80 / 100 %, troncature à 750 tokens input et routage `ministral-8b-latest` sur requêtes simples. |
| **R6** | Données Open Agenda bruitées (2032) ou biais territorial | **4 · Moyenne** | Filtre ODSQL (`aujourd'hui à +1 an`), normalisation casse/CEDEX (`PARIS`/`Paris`), archivage Parquet GCS avant purge et schema check bloquant. |
| **R7** | Retard planning lié à l'alternance (3 j/sem.) | **4 · Moyenne** | Buffer de `5 j/h` en S11 et arbitrage MoSCoW permettant de geler les *Could-Have* (`US-11`/`US-12`). |
| **R8** | Non-conformité RGPD (géoloc / historiques) | **3 · Faible** | Collecte limitée à la ville (zéro GPS), opt-in explicite, TTL 30 j Redis et hash SHA-256 dans Langfuse. |

---

## 5. Estimation des coûts FinOps (Build & OPEX)

### 5.1 Investissement initial (BUILD) : **3 450 €**

| Poste de dépense (Build) | Détail et hypothèses de calcul | Total estimé |
| :--- | :--- | :---: |
| **Ressources humaines (Alternant)** | 3 mois d'alternance Data Engineer (coût chargé après aides : `~1 050 €/mois`) | **3 150 €** |
| **Setup Cloud & Environnements** | Environnements GCP (`dev`, `staging`, `prod`), Artifact Registry, tests de charge, stockage | **140 €** |
| **Indexation initiale & Tests IA** | Vectorisation nationale (`~62 900` chunks mesurés, calibrés à `~65 000` via `mistral-embed` à `0,10 $/1M tok.`, soit `~1,26 $` le 1er passage) + benchmarks Ragas | **60 €** |
| **Accompagnement DPO / Revue Sécu** | Audit interne de conformité RGPD et validation du contrat d'interface API (`0,5 j/h` interne) | **100 €** |

### 5.2 Coût d'exploitation mensuel (OPEX) selon la charge

Modélisation sur **1 000 utilisateurs actifs/mois** (**50 000 req/mois**, 750 tokens input / 300 tokens output, 20 % de cache hit Redis) et projection **Scale ×10** (10 000 MAU / **500 000 req/mois**) :

| Service / Composant | Dimensionnement & Usage mensuel | OPEX MVP (50K req/m) | Scale ×10 (500K req/m) |
| :--- | :--- | :---: | :---: |
| **Mistral AI : Génération** | `mistral-small-latest` (40K req effectives après 20 % cache) | **~13 €** | ~130 € |
| **Mistral AI : Embeddings** | `mistral-embed` (50K req + sync nocturne `~5 000` nouveaux chunks/mois) | **~3 €** | ~25 € |
| **GCP Cloud Run (API + Reranker)** | 1 instance active (2 vCPU, 4 Go RAM pour Cross-Encoder) + autoscaling | **~58 €** | ~320 € |
| **Qdrant Vector DB (`eu-west`)** | Instance dédiée 2 vCPU / 4 Go RAM / 20 Go SSD + snapshots GCS | **~55 €** | ~240 € |
| **GCP Memorystore (Redis)** | Instance Basic 1 Go (mémoire 10 tours + cache LRU 15 min) | **~34 €** | ~95 € |
| **Agent Web (Serper API)** | Fallback sur `~10 %` des requêtes (`5 000` recherches/mois au MVP) | **~5 €** | ~50 € |
| **Langfuse + Cloud Logging/Secrets** | Cloud Run 0,5 vCPU + Cloud SQL micro + logs + Secret Manager | **~27 €** | ~110 € |
| **TOTAL OPEX MENSUEL** | — | **~195 € / mois** | **~970 € / mois** |

### 5.3 Cinq leviers d'optimisation FinOps

1. **Cache sémantique Redis (TTL 15 min)** : absorbe les requêtes fréquentes par ville/week-end sans appeler Qdrant ni Mistral (**-20 %** sur les appels LLM et la latence).
2. **Routage intelligent de modèle** : classifieur léger orientant salutations et questions fermées vers `ministral-8b-latest` (2,5× moins cher) (**-25 % à -35 %** sur la facture tokens).
3. **Compression du contexte RAG** : injection des **3 meilleurs événements** après reranking (vs 5 au POC) avec plafond strict à `750` tokens input / `300` output (**-30 %** de tokens input).
4. **Synchronisation incrémentale (`updatedat`)** : seuls les événements nouveaux ou modifiés sont re-vectorisés la nuit (`~1,26 $` au 1er passage) (**-85 %** sur le coût d'embeddings).
5. **Garde-fous budgétaires GCP** : alertes à **50 %, 80 % et 100 %** du plafond mensuel (**220 €**) + *rate limiter* à `20 req/h` par IP/utilisateur (**0 €** de dépassement imprévu).

---

## 6. Bilan technique : défis du POC résolus pour la production

| Défi technique identifié | Diagnostic réel & Solution mise en œuvre |
| :--- | :--- |
| **1. Bruit temporel Open Agenda (`86,1 %` passées & fiches `2032`)** | Au relevé national du 17/12/2026, `334 916` fiches couvraient `-1 à +1 an` (dont `86,1 %` déjà passées) et `4 190` dépassaient `+1 an`. Solution : fenêtre chaude stricte (`aujourd'hui -> +1 an`, `46 588` actifs), filtre ODSQL et archivage Parquet GCS avant purge Qdrant. |
| **2. Mélange entre événements d'un même lieu (`Q06 Vendôme`)** | Deux concerts au Minotaure présents dans le Top-5 entraînaient des mélanges de titres dans le résumé LLM. Solution : ajout d'un Reranker Cross-Encoder limitant le contexte à **3 événements distincts**. |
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

Retrouvez l'ensemble de mes réalisations détaillées (contextes métiers, architectures, métriques et retours d'expérience) sur [**github.com/GodiForge**](https://github.com/GodiForge) et mon portfolio dédié [**GodiForge/Mikael-Godinho**](https://github.com/GodiForge/Mikael-Godinho) · LinkedIn : [**linkedin.com/in/mikael-godinho**](https://www.linkedin.com/in/mikael-godinho).

| Projet (Dépôt GitHub) | Réalisation clé & Résultats | Logiciels & Outils | Compétences & Valeur ajoutée |
| :--- | :--- | :--- | :--- |
| [p01\_decouverte\_formation\_data\_engineer](https://github.com/GodiForge/p01_decouverte_formation_data_engineer) | Diagnostic de positionnement, cartographie des compétences et planification agile | `Git`, `GitHub`, `Markdown`, `Notion / Outline` | Cadrage de parcours et structuration documentaire |
| [p02-analyse-donnees-systemes-educatifs](https://github.com/GodiForge/p02-analyse-donnees-systemes-educatifs) | Nettoyage et analyse statistique Banque Mondiale pour ciblage de marchés EdTech | `Python`, `Pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `uv` | Qualité de données, statistiques et dataviz décisionnelle |
| [p03-creation-bdd-sql-laplace-immo](https://github.com/GodiForge/p03-creation-bdd-sql-laplace-immo) | Modélisation (`MCD/MLD/MPD`), création d'une BDD relationnelle `3NF` (DVF) et prix au m² | `SQL`, `UML`, `SGBDR`, `CTE`, `Window Functions` | Architecture relationnelle et requêtage SQL avancé |
| [p04-audit-cube-olap-supersmartmarket](https://github.com/GodiForge/p04-audit-cube-olap-supersmartmarket) | Audit qualité d'un environnement BI / cube OLAP et plan de remédiation | `OLAP / BI`, `SQL`, `Data Quality`, `Gouvernance` | Audit d'architecture data et appui à la décision |
| [p05-medical-data-to-mongodb](https://github.com/GodiForge/p05-medical-data-to-mongodb) | Migration automatisée de données médicales vers MongoDB conteneurisé et sécurisé | `Python`, `MongoDB`, `Docker`, `NoSQL`, `RBAC` | Conteneurisation de flux, sécurité RBAC et runbook |
| [p06-predict-conso-seattle-energy](https://github.com/GodiForge/p06-predict-conso-seattle-energy) | Feature engineering et régression supervisée exposée via API | `Python`, `Scikit-learn`, `Pandas`, `API REST`, `Git` | Modélisation ML supervisée et exposition via API |
| [p07-nos-cites-airbnb-mongodb](https://github.com/GodiForge/p07-nos-cites-airbnb-mongodb) | Modélisation documentaire et pipelines d'agrégation NoSQL sur données Airbnb | `Python`, `MongoDB`, `Aggregation Framework` | Architecture NoSQL et requêtage analytique massif |
| [p08\_green-and-coop](https://github.com/GodiForge/p08_green-and-coop) | Déploiement et validation par plans de tests d'une infrastructure de collecte multi-sources | `Python`, `Airbyte`, `Docker`, `MongoDB`, `Tests` | Intégration data de bout en bout et plans de tests |
| [p09-indutech-tickets-poc](https://github.com/GodiForge/p09-indutech-tickets-poc) | Architecture Cloud et traitement distribué / temps réel de tickets techniques | `Cloud`, `Apache Spark`, `Redpanda`, `Databricks` | Streaming temps réel, traitement distribué et Cloud |
| [p10-bottleneck-kestra-pipeline](https://github.com/GodiForge/p10-bottleneck-kestra-pipeline) | Orchestration automatisée de flux analytiques haute performance avec tests | `Kestra`, `DuckDB`, `Python`, `SQL`, `Tests auto.` | Orchestration de DAGs, analytique rapide et CI/CD |
| [p11-puls-events-rag](https://github.com/GodiForge/p11-puls-events-rag) | Chatbot culturel RAG Open Agenda (`1 496` événements, `2 020` chunks) : Hit Rate@5 `100 %`, Ragas `0,81–0,92` | `Python 3.12`, `LangChain`, `Mistral AI`, `Faiss`, `Ragas` | Pipeline RAG, embeddings 1 024D et évaluation LLM |
| [p12-sport-data-solution-poc](https://github.com/GodiForge/p12-sport-data-solution-poc) | Automatisation des pipelines d'une plateforme sportive, optimisation SQL et suivi des flux | `Kestra`, `Databricks`, `SQL`, `Python`, `Monitoring` | Pilotage d'infrastructure data et qualité continue |
| [p13\_systeme\_ia\_du\_poc\_au\_mvp\_et\_portfolio\_data\_engineer](https://github.com/GodiForge/p13_systeme_ia_du_poc_au_mvp_et_portfolio_data_engineer) | Design & pilotage POC vers MVP (`< 2 s` p50, Redis, `smolagents`, RGPD) : `3 450 €` Build / `~195 €/mois` OPEX | `GCP Cloud Run`, `Qdrant`, `Mistral AI`, `Redis`, `Langfuse` | Architecture IA scalable, cadrage produit et FinOps |
