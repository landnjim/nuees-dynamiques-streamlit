import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# =========================
#  Configuration Streamlit
# =========================

st.set_page_config(
    page_title="Algorithme des nuées dynamiques",
    layout="wide",
)

# =========================
#  Classe DynamicClusters
# =========================

class DynamicClusters:
    """
    Implémentation simplifiée de la méthode des nuées dynamiques (Diday, 1971).
    """

    def __init__(self,
                 n_clusters=2,
                 n_prototypes=2,
                 max_iter=100,
                 tol=1e-4,
                 random_state=None,
                 verbose=False):
        self.n_clusters = n_clusters
        self.n_prototypes = n_prototypes
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.verbose = verbose

        self.labels_ = None
        self.prototype_indices_ = None
        self.inertia_ = None

    def _squared_euclidean(self, A, B):
        A2 = np.sum(A ** 2, axis=1, keepdims=True)
        B2 = np.sum(B ** 2, axis=1)[np.newaxis, :]
        AB = A @ B.T
        return A2 + B2 - 2 * AB

    def _compute_D(self, X, prototype_indices):
        n_samples = X.shape[0]
        K = self.n_clusters
        D = np.zeros((n_samples, K))

        for i in range(K):
            idx = prototype_indices[i]
            if len(idx) == 0:
                D[:, i] = np.inf
                continue

            prototypes = X[idx]
            dist2 = self._squared_euclidean(X, prototypes)
            D[:, i] = np.mean(dist2, axis=1)

        return D

    def _choose_prototypes_in_cluster(self, X, member_indices, n_prototypes):
        if len(member_indices) == 0:
            return []

        if len(member_indices) <= n_prototypes:
            return list(member_indices)

        X_sub = X[member_indices]
        dist2 = self._squared_euclidean(X_sub, X_sub)
        scores = dist2.sum(axis=1)
        best_local_idx = np.argsort(scores)[:n_prototypes]
        return [member_indices[i] for i in best_local_idx]

    def _compute_inertia(self, D, labels):
        idx = np.arange(D.shape[0])
        return np.sum(D[idx, labels])

    def fit(self, X):
        X = np.asarray(X)
        n_samples = X.shape[0]
        K = self.n_clusters
        m = self.n_prototypes

        rng = np.random.default_rng(self.random_state)

        if K * m > n_samples:
            raise ValueError(
                "K * n_prototypes doit être <= nombre d'échantillons."
            )

        all_indices = np.arange(n_samples)
        rng.shuffle(all_indices)
        prototype_indices = []
        start = 0
        for _ in range(K):
            idx = all_indices[start:start + m]
            prototype_indices.append(list(idx))
            start += m

        labels = np.zeros(n_samples, dtype=int)
        previous_inertia = np.inf

        for it in range(self.max_iter):
            D = self._compute_D(X, prototype_indices)
            labels = np.argmin(D, axis=1)

            new_prototype_indices = []
            for i in range(K):
                members = np.where(labels == i)[0]
                if len(members) == 0:
                    new_idx = rng.choice(n_samples, size=m, replace=False)
                    new_prototype_indices.append(list(new_idx))
                else:
                    new_idx = self._choose_prototypes_in_cluster(
                        X, members, m
                    )
                    new_prototype_indices.append(new_idx)

            inertia = self._compute_inertia(D, labels)

            if self.verbose:
                print(f"Itération {it+1}: S(L) = {inertia:.6f}")

            if abs(previous_inertia - inertia) < self.tol:
                if self.verbose:
                    print("Convergence atteinte.")
                prototype_indices = new_prototype_indices
                break

            prototype_indices = new_prototype_indices
            previous_inertia = inertia

        self.labels_ = labels
        self.prototype_indices_ = prototype_indices
        self.inertia_ = inertia
        return self

    def predict(self, X):
        if self.prototype_indices_ is None:
            raise ValueError("Le modèle doit être ajusté avec fit() avant predict().")

        X = np.asarray(X)
        D = self._compute_D(X, self.prototype_indices_)
        return np.argmin(D, axis=1)

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_


# =========================
#  Interface utilisateur
# =========================

st.title("Algorithme des nuées dynamiques (Diday, 1971)")

st.markdown(
    """
Cette application applique l'algorithme des **nuées dynamiques** à un dataset 2D :

- Choix du **nombre de classes** \\(K\\),
- Choix du **nombre d'étalons par classe**,
- Visualisation des **clusters** et des **étalons**,
- Résumé des clusters + export des résultats en CSV.

"""
)

with st.expander("🧠 Rappel théorique (résumé)", expanded=False):
    st.markdown(
        r"""
L'idée des nuées dynamiques :

1. On choisit un nombre de classes \\(K\\) et, pour chaque classe \\(i\\), un ensemble d'**étalons** \\(E_i\\).
2. Pour chaque point \\(x\\), on calcule sa **dissimilarité** à chaque classe :
   \\[
   D(x, E_i) = \\text{moyenne des distances au carré entre } x \\text{ et les étalons de } E_i.
   \\]
3. On affecte \\(x\\) à la classe \\(i\\) qui minimise \\(D(x,E_i)\\).
4. On **met à jour les étalons** de chaque classe en choisissant les points les plus centraux (de type *medoids*).
5. On répète jusqu'à stabilisation du critère :
   \\[
   S(L) = \\sum_x D(x, E_{L(x)}),
   \\]
   qui mesure la compacité globale de la partition.

Comparé à *k-means*, les nuées dynamiques utilisent **plusieurs étalons par classe**, ce qui permet de mieux représenter des formes de clusters plus complexes.
"""
    )

# =========== Sidebar : paramètres ===========

st.sidebar.header("⚙️ Paramètres")

uploaded_file = st.sidebar.file_uploader("Téléverser un fichier CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.sidebar.subheader("Colonnes numériques")
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(numeric_cols) < 2:
        st.error("Le dataset doit contenir au moins 2 colonnes numériques.")
    else:
        x_col = st.sidebar.selectbox("Colonne pour l'axe X", numeric_cols, index=0)
        y_col = st.sidebar.selectbox(
            "Colonne pour l'axe Y",
            numeric_cols,
            index=1 if len(numeric_cols) > 1 else 0,
        )

        n_clusters = st.sidebar.number_input(
            "Nombre de clusters (K)", min_value=2, max_value=10, value=3, step=1
        )
        n_prototypes = st.sidebar.number_input(
            "Nombre d'étalons par cluster", min_value=1, max_value=50, value=5, step=1
        )
        max_iter = st.sidebar.number_input(
            "Nombre maximal d'itérations",
            min_value=10,
            max_value=1000,
            value=200,
            step=10,
        )
        tol = st.sidebar.number_input(
            "Tolérance sur S(L)", min_value=1e-8, max_value=1e-1, value=1e-5, format="%.1e"
        )
        random_state = st.sidebar.number_input(
            "Graine aléatoire (random_state)", min_value=0, max_value=10_000, value=0, step=1
        )

        lancer = st.sidebar.button("🚀 Lancer le clustering")

        st.subheader("Aperçu du dataset")
        st.dataframe(df.head())

        if lancer:
            # =========================
            #  Exécution de l'algorithme
            # =========================
            X = df[[x_col, y_col]].values

            model = DynamicClusters(
                n_clusters=int(n_clusters),
                n_prototypes=int(n_prototypes),
                max_iter=int(max_iter),
                tol=float(tol),
                random_state=int(random_state),
                verbose=False,
            )

            labels = model.fit_predict(X)

            # Enrichir le DataFrame avec le cluster
            df_results = df.copy()
            df_results["cluster"] = labels

            # =========================
            #  Affichage des résultats
            # =========================

            col_plot, col_stats = st.columns([2, 1])

            with col_plot:
                st.subheader("Visualisation des clusters")

                fig, ax = plt.subplots(figsize=(8, 6))

                # points
                for k in range(model.n_clusters):
                    cluster_points = X[labels == k]
                    ax.scatter(
                        cluster_points[:, 0],
                        cluster_points[:, 1],
                        label=f"Cluster {k}",
                        alpha=0.8,
                    )

                # étalons
                for k, proto_idx in enumerate(model.prototype_indices_):
                    protos = X[proto_idx]
                    ax.scatter(
                        protos[:, 0],
                        protos[:, 1],
                        marker="X",
                        s=200,
                        edgecolors="black",
                        linewidths=1.5,
                        label=f"Ét alons cluster {k}",
                    )

                ax.set_title("Nuées dynamiques sur le dataset")
                ax.set_xlabel(x_col)
                ax.set_ylabel(y_col)
                ax.legend()
                ax.grid(True)

                st.pyplot(fig)

            with col_stats:
                st.subheader("Résumé des clusters")

                st.markdown(f"**Inertie finale S(L)** : `{model.inertia_:.4f}`")

                # Tableau récapitulatif par cluster
                summary = (
                    df_results.groupby("cluster")[[x_col, y_col]]
                    .agg(["count", "mean"])
                    .reset_index()
                )
                # Renommer les colonnes pour plus de lisibilité
                summary.columns = [
                    "cluster",
                    f"{x_col}_count",
                    f"{x_col}_mean",
                    f"{y_col}_count",
                    f"{y_col}_mean",
                ]

                st.dataframe(summary)

                # Bouton de téléchargement des résultats
                csv_bytes = df_results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Télécharger les données avec clusters (CSV)",
                    data=csv_bytes,
                    file_name="resultats_nuees_dynamiques.csv",
                    mime="text/csv",
                )

                st.markdown(
                    """
                    **Interprétation rapide :**
                    - `*_count` = nombre de points dans le cluster,
                    - `*_mean` = moyenne de la coordonnée dans ce cluster,
                    - Une inertie S(L) plus faible signifie des clusters plus compacts
                      (à nombre de clusters identique).
                    """
                )

else:
    st.info("➡️ Téléversez un fichier CSV dans la barre latérale pour commencer.")
