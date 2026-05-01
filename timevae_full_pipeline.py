# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import numpy as np
# import cv2
# from sklearn.decomposition import PCA
# import streamlit as st
# from PIL import Image

# # ================================
# # DEVICE
# # ================================
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print("Using device:", device)

# # ================================
# # LOAD EMBEDDINGS
# # ================================
# embeddings = np.load("patient_embeddings_seq.npy")   # [N, T, 128]
# labels = np.load("patient_labels.npy")

# embeddings = torch.tensor(embeddings, dtype=torch.float32).to(device)
# labels = torch.tensor(labels, dtype=torch.long).to(device)

# if len(embeddings.shape) == 2:
#     embeddings = embeddings.unsqueeze(1)

# # ================================
# # REPARAMETERIZATION
# # ================================
# def reparameterize(mu, logvar):
#     std = torch.exp(0.5 * logvar)
#     eps = torch.randn_like(std)
#     return mu + eps * std

# # ================================
# # MODEL COMPONENTS
# # ================================
# class TemporalEncoder(nn.Module):
#     def __init__(self, input_dim, d_model=128):
#         super().__init__()
#         self.input_proj = nn.Linear(input_dim, d_model)
#         encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, batch_first=True)
#         self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

#     def forward(self, x):
#         x = self.input_proj(x)
#         return self.transformer(x)

# class LatentSpace(nn.Module):
#     def __init__(self, d_model, latent_dim=64):
#         super().__init__()
#         self.mu = nn.Linear(d_model, latent_dim)
#         self.logvar = nn.Linear(d_model, latent_dim)

#     def forward(self, x):
#         x = x.mean(dim=1)
#         mu = self.mu(x)
#         logvar = self.logvar(x)
#         z = reparameterize(mu, logvar)
#         return z, mu, logvar

# class TemporalDecoder(nn.Module):
#     def __init__(self, latent_dim, output_dim, seq_len):
#         super().__init__()
#         self.seq_len = seq_len
#         self.output_dim = output_dim
#         self.fc = nn.Linear(latent_dim, seq_len * output_dim)

#     def forward(self, z):
#         x = self.fc(z)
#         return x.view(-1, self.seq_len, self.output_dim)

# class RiskHead(nn.Module):
#     def __init__(self, latent_dim):
#         super().__init__()
#         self.net = nn.Sequential(nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, 3))

#     def forward(self, z):
#         return self.net(z)

# class TimeVAE(nn.Module):
#     def __init__(self, input_dim, seq_len):
#         super().__init__()
#         self.encoder = TemporalEncoder(input_dim)
#         self.latent = LatentSpace(128)
#         self.decoder = TemporalDecoder(64, input_dim, seq_len)
#         self.risk_head = RiskHead(64)

#     def forward(self, x):
#         enc = self.encoder(x)
#         z, mu, logvar = self.latent(enc)
#         recon = self.decoder(z)
#         logits = self.risk_head(z)
#         return recon, logits, mu, logvar, z

# # ================================
# # LOSS
# # ================================
# def vae_loss(recon, x, mu, logvar):
#     recon_loss = F.mse_loss(recon, x)
#     kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
#     return recon_loss, kl_loss

# # ================================
# # TRAIN
# # ================================
# def train_timevae(epochs=10):
#     X, y = embeddings, labels
#     N, T, D = X.shape
#     model = TimeVAE(D, T).to(device)
#     optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

#     for epoch in range(epochs):
#         model.train()
#         recon, logits, mu, logvar, z = model(X)
#         recon_l, kl_l = vae_loss(recon, X, mu, logvar)
#         cls_loss = F.cross_entropy(logits, y)
#         loss = recon_l + kl_l + 0.5 * cls_loss

#         optimizer.zero_grad()
#         loss.backward()
#         torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
#         optimizer.step()

#         preds = torch.argmax(torch.softmax(logits, dim=1), dim=1)
#         acc = (preds == y).float().mean().item()
#         print(f"Epoch {epoch+1} | Loss: {loss.item():.4f} | Acc: {acc:.4f}")

#     # Save model and outputs
#     torch.save(model.state_dict(), "timevae_model.pt")
#     recon_np = recon.detach().cpu().numpy()   # <-- detach here
#     z_np = z.detach().cpu().numpy()           # <-- detach here
#     np.save("reconstructed_trajectory.npy", recon_np)
#     np.save("latent_trajectory.npy", z_np)
#     print("✅ Model saved with reconstructed trajectories and latent vectors")

#     return model

# # ================================
# # FEATURE EXTRACTION / WEEKLY
# # ================================
# def get_week_features(model, sample, week_idx=None):
#     """
#     Returns reconstructed features and latent vector.
#     If week_idx is None, returns full sequence.
#     """
#     model.eval()
#     with torch.no_grad():
#         recon, logits, mu, logvar, z = model(sample)
#     recon_np = recon.cpu().numpy()
#     z_np = z.cpu().numpy()
#     if week_idx is not None:
#         return recon_np[:, week_idx, :], z_np
#     return recon_np, z_np

# def process_fetal_features(recon_np, n_components=5):
#     """
#     PCA + normalization for plotting / downstream image gen
#     """
#     if len(recon_np.shape) == 3:
#         recon_np = recon_np[0]
#     pca = PCA(n_components=n_components)
#     traj = pca.fit_transform(recon_np)
#     # normalize 0-1
#     traj = (traj - traj.min()) / (traj.max() - traj.min() + 1e-8)
#     return traj

# # ================================
# # STREAMLIT INTERFACE (optional)
# # ================================
# def display_fetal_growth(traj):
#     """
#     traj: output from process_fetal_features
#     """
#     feature_names = ["Fetal Growth Index", "CRL", "Head Circumference", "Maternal Health", "Growth Stability"]
#     total_weeks = traj.shape[0]

#     st.title("Fetal Growth Trajectory")

#     if "week_idx" not in st.session_state:
#         st.session_state.week_idx = 0
#     week_idx = st.session_state.week_idx

#     st.subheader(f"Week {week_idx+1}")
#     st.write({feature_names[f]: traj[week_idx, f] for f in range(5)})

#     # Draw bar image
#     h, w = 500, 900
#     frame = np.ones((h, w, 3), dtype=np.uint8) * 255
#     for f in range(5):
#         val = int(traj[week_idx, f] * 400)
#         cv2.rectangle(frame, (250, 80 + f*70), (250 + val, 110 + f*70), (0, 0, 255), -1)
#         cv2.putText(frame, feature_names[f], (20, 100 + f*70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0),1)

#     img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#     st.image(Image.fromarray(img))

#     # Navigation buttons
#     col1, col2, col3 = st.columns([1,1,1])
#     if col1.button("Previous Week", key="prev_week"):
#         st.session_state.week_idx = max(0, st.session_state.week_idx-1)
#     if col2.button("Next Week", key="next_week"):
#         st.session_state.week_idx = min(total_weeks-1, st.session_state.week_idx+1)
#     if col3.button("Stop", key="stop_app"):
#         st.stop()

# # ================================
# # MAIN
# # ================================
# if __name__ == "__main__":
#     st.set_page_config(page_title="Fetal Growth Trajectory", layout="wide")
#     model = train_timevae()
#     model.eval()

#     # Sample patient
#     sample = embeddings[0:1]
#     recon_np, z_np = get_week_features(model, sample)
#     traj = process_fetal_features(recon_np)

#     # Print risk
#     _, logits, _, _, _ = model(sample)
#     probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
#     pred = np.argmax(probs)
#     classes = ["Low","Medium","High"]
#     print("\n===== FINAL OUTPUT =====")
#     print("Predicted Risk Level:", classes[pred])
#     print("Probabilities:", {classes[i]: f"{probs[i]:.4f}" for i in range(3)})

#     # Display Streamlit bar chart
#     display_fetal_growth(traj)