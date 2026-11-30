import numpy as np
import matplotlib.pyplot as plt
# from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
from scipy.sparse.linalg import svds

#(except for ready-made functions such as np.linalg.svd, etc.

# A = UΣVT -> ATA = VΣ2V^T
def my_svd(A):
    #AᵀA:
    ATA = A.T @ A


    eigvals, eigvecs = np.linalg.eigh(ATA)
    # print(f"eigvals : {eigvals}")
    # print(f"eigvecs : {eigvecs}")

    eigvals = np.maximum(eigvals, 0)

    # Sort eigenvalues and eigenvectors in descending order
    idx = np.argsort(eigvals)[::-1]
    eigvals = eigvals[idx]
    eigvecs = eigvecs[:,idx]

    #get singular val
    # σ = √λ
    singular_values = np.sqrt(eigvals)

    #get Σ = diag(σ)
    sigma = np.diag(singular_values)

    #get Uᵢ = (A·vᵢ)/σᵢ
    m = A.shape[0]
    r = len(singular_values)
    U = np.zeros((m,r))

    for i in range(r):
        if singular_values[i] > 1e-10:
            U[:,i] = (A @ eigvecs[:,i]) / singular_values[i]

    # print(U)

    Vt = eigvecs.T
    # print(Vt)

    #check
    #A = UΣVᵀ
    A_rec = U @ sigma @ Vt
    # print(A_rec)
    # print(np.allclose(A, A_rec))

    return U, sigma, Vt

# Test matrix
tests = [
    np.array([[1, 2], [3, 4], [5, 6]], dtype=float),
    np.array([[2, 0], [1, 3]], dtype=float),
    np.array([[1, 2, 3], [4, 5, 6]], dtype=float),
]

# for A in tests:
#     U1, S, Vt = my_svd(A)
#     print("A:\n", A)
#     print("U Σ Vᵀ:\n", U1 @ S @ Vt)
#     print("equal:", np.allclose(A, U1 @ S @ Vt))
#     print()

#------------------------------------------------------------------------
#task 2

file_path = 'ratings.csv'
df = pd.read_csv(file_path)
#matrix
ratings_matrix = df.pivot(index='userId', columns='movieId',
values='rating')

#analytics
# print("Shape:", ratings_matrix.shape)
# print("Missing values:")
# print(ratings_matrix.isna().sum().sum())
# Shape: (610, 9724) - 610 users, 9724 films
# 610 × 9724 = 5 931 640
# Missing values:
# 5 830 804

ratings_matrix = ratings_matrix.dropna(thresh=50, axis=0) #films
ratings_matrix = ratings_matrix.dropna(thresh=20, axis=1) #users

# print(ratings_matrix.shape)

ratings_matrix_filled = ratings_matrix.fillna(2.5) #fill rating like average
# print(ratings_matrix_filled.isna().sum().sum())  # -> 0

R = ratings_matrix_filled.values
# print(R.shape)
user_ratings_mean = np.mean(R, axis=1)
# print(user_ratings_mean[:10])

R_demeaned = R - user_ratings_mean.reshape(-1, 1)

#SVD


U, sigma, Vt = svds(R_demeaned, k=3)

# print(U.shape)
# print(sigma.shape)
# print(Vt.shape)
# (385, 3)
# (3,)
# (3, 1247)

#visualisation

fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(U[:, 0], U[:, 1], U[:, 2])
ax.set_title('Users')
ax.set_xlabel('Feature 1')
ax.set_ylabel('Feature 2')
ax.set_zlabel('Feature 3')
plt.show()

movies_3d = Vt.T
# print(movies_3d.shape)
fig_m = plt.figure(figsize=(10, 8))
ax_movie = fig_m.add_subplot(111, projection='3d')

ax_movie.scatter(movies_3d[:, 0], movies_3d[:, 1], movies_3d[:, 2])
ax_movie.set_title('Movies')
ax_movie.set_xlabel('Feature 1')
ax_movie.set_ylabel('Feature 2')
ax_movie.set_zlabel('Feature 3')
plt.show()

#-----------------
#Task3
# print(sigma)
Sigma = np.diag(sigma)
# print(Sigma)

all_user_predicted_ratings = np.dot (np.dot (U, Sigma), Vt) + user_ratings_mean.reshape(-1, 1)

preds_df = pd.DataFrame(all_user_predicted_ratings, columns=ratings_matrix.columns, index=ratings_matrix.index)
# print(preds_df.head())

#doing rec table
reccommendations = preds_df.copy()
reccommendations[ratings_matrix.notna()] = np.nan
# print(reccommendations.head())

movies_dw = pd.read_csv('movies.csv')
# print(movies_dw.head())
def recommend_movies(user_id, n =10):
    user_predictions = reccommendations.loc[user_id]

    top_movies = user_predictions.sort_values(ascending=False).head(n)
    top_movies_id = top_movies.index

    selected = movies_dw[movies_dw["movieId"].isin(top_movies_id)][['movieId', 'title', 'genres']]
    return selected

print(recommend_movies(1))
# print(recommend_movies(50))
# print(recommend_movies(102))

#---------
#k

U, sigma, Vt = svds(R_demeaned, k=20)

Sigma = np.diag(sigma)
# print(Sigma)

all_user_predicted_ratings = np.dot (np.dot (U, Sigma), Vt) + user_ratings_mean.reshape(-1, 1)

preds_df = pd.DataFrame(all_user_predicted_ratings, columns=ratings_matrix.columns, index=ratings_matrix.index)
# print(preds_df.head())

#doing rec table
reccommendations = preds_df.copy()
reccommendations[ratings_matrix.notna()] = np.nan

print(recommend_movies(1))
# print(recommend_movies(50))
# print(recommend_movies(102))