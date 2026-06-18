from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

df = pd.read_csv('dataset.csv')

df = df.dropna()
df = df.drop_duplicates(subset=['track_name', 'artists'])

df['key_sin'] = np.sin(2 * np.pi * df['key'] / 12)
df['key_cos'] = np.cos(2 * np.pi * df['key'] / 12)

features = ['key_sin', 'key_cos', 'mode', 'tempo', 'acousticness', 'valence', 'energy', 'instrumentalness']

scaler = MinMaxScaler()
df_scaled = df.copy()
df_scaled[features] = scaler.fit_transform(df[features])

kmeans = KMeans(n_clusters=10, random_state=42)
df_scaled['cluster'] = kmeans.fit_predict(df_scaled[features])
df['cluster'] = df_scaled['cluster']


@app.route('/', methods=['POST'])
def rekomendasi():
    req_data = request.get_json()
    song_title = req_data.get('judul_lagu', '')
    artist_name = req_data.get('nama_artis', '')

   # 1. Tarik data bobot dari Android (isinya 7 angka)
    user_weights = req_data.get('bobot_user', [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    
    # 2. GANDAKAN index 0 (Key) biar totalnya jadi 8 angka
    final_weights = [
        user_weights[0], # Ini buat nembak key_sin
        user_weights[0], # Ini buat nembak key_cos
        user_weights[1], # mode
        user_weights[2], # tempo
        user_weights[3], # acousticness
        user_weights[4], # valence
        user_weights[5], # energy
        user_weights[6]  # instrumentalness
    ]
    
    weights_array = np.array(final_weights)

    
    target_song = df[(df['track_name'].str.lower().str.contains(song_title.lower(), na=False, regex=False)) & 
                     (df['artists'].str.lower().str.contains(artist_name.lower(), na=False, regex=False))]
    
    if target_song.empty:
        return jsonify({"status": "error", "pesan": "Lagu tidak ditemukan di dataset"}), 404
        
    song_index = target_song.index[0]
    target_cluster = df.loc[song_index, 'cluster']
    
    cluster_indices = df[df['cluster'] == target_cluster].index
    filtered_scaled = df_scaled.loc[cluster_indices]
    filtered_df = df.loc[cluster_indices]
    
    target_features_weighted = filtered_scaled.loc[song_index, features].values.reshape(1, -1) * weights_array
    all_features_weighted = filtered_scaled[features].values * weights_array
    
    sim_scores = cosine_similarity(target_features_weighted, all_features_weighted)[0]
    
    filtered_df_copy = filtered_df.copy()
    filtered_df_copy['similarity_score'] = sim_scores
    
    hasil = filtered_df_copy.sort_values(by='similarity_score', ascending=False).iloc[1:6]
    
    hasil['similarity_score'] = (hasil['similarity_score'] * 100).round(2)
    
    data_hasil = hasil[['track_name', 'artists', 'track_genre', 'similarity_score']].to_dict(orient='records')
    
    return jsonify({
        "status": "sukses",
        "lagu_referensi": f"{song_title} oleh {artist_name}",
        "rekomendasi": data_hasil
    }), 200


if __name__ == '__main__':
    # Berjalan di localhost port 5000
    app.run(debug=True, host='0.0.0.0', port=5000)