#!/usr/bin/env python3
"""
ArcFace Training Script - Activate TRUE Angular Margin Loss
This script trains an ArcFace model with angular margin loss: cos(θ + m)
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import sqlite3
from PIL import Image
import pickle
from sklearn.preprocessing import LabelEncoder
import cv2
from tqdm import tqdm
import logging

# Import our ArcFace components
from arcface_loss import ArcFaceModel, ArcFaceLoss
from face_recognition_model import FaceRecognitionModel

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StudentDataset(Dataset):
    """Dataset for training ArcFace with student faces"""
    
    def __init__(self, db_path='data/attendance.db', img_size=112):
        self.img_size = img_size
        self.face_recognizer = FaceRecognitionModel()
        
        # Load student data from database
        self.students_data = []
        self.labels = []
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Get all students with face embeddings
        cursor.execute("""
            SELECT employee_id, name, face_embedding 
            FROM employees 
            WHERE face_embedding IS NOT NULL
        """)
        
        rows = cursor.fetchall()
        logger.info(f"Found {len(rows)} students with face data")
        
        for student_id, name, embedding_blob in rows:
            # Deserialize face embedding
            embedding = pickle.loads(embedding_blob)
            self.students_data.append({
                'id': student_id,
                'name': name,
                'embedding': embedding
            })
            self.labels.append(name)
        
        conn.close()
        
        # Encode labels
        self.label_encoder = LabelEncoder()
        if self.labels:
            self.encoded_labels = self.label_encoder.fit_transform(self.labels)
            self.num_classes = len(self.label_encoder.classes_)
            logger.info(f"Classes: {self.label_encoder.classes_}")
        else:
            logger.error("No student data found!")
            self.num_classes = 0
    
    def __len__(self):
        return len(self.students_data)
    
    def __getitem__(self, idx):
        # For training, we use the pre-computed embeddings
        # In a real scenario, you'd load and augment actual face images
        student = self.students_data[idx]
        embedding = torch.FloatTensor(student['embedding'])
        label = torch.LongTensor([self.encoded_labels[idx]])
        
        return embedding, label.squeeze()

def train_arcface_model(epochs=50, batch_size=8, learning_rate=0.001):
    """Train ArcFace model with angular margin loss"""
    
    logger.info("🚀 Starting ArcFace Training with Angular Margin Loss")
    
    # Check if we have data
    dataset = StudentDataset()
    if dataset.num_classes == 0:
        logger.error("❌ No student data found! Please register students first.")
        return False
    
    if dataset.num_classes < 2:
        logger.warning("⚠️ Only 1 student found. Need at least 2 students for training.")
        logger.info("Tip: Register more students to improve training.")
    
    # Create data loader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # ArcFace model with TRUE angular margin loss
    embedding_dim = 512  # FaceNet embedding dimension
    arcface_model = ArcFaceModel(
        embedding_dim=embedding_dim,
        num_classes=dataset.num_classes,
        margin=0.5,    # Angular margin m
        scale=64       # Scale factor s
    ).to(device)
    
    # Loss function with TRUE ArcFace angular margin loss
    criterion = ArcFaceLoss(
        embedding_dim=embedding_dim,
        num_classes=dataset.num_classes,
        margin=0.5,    # cos(θ + m) - this is the TRUE ArcFace formula
        scale=64
    ).to(device)
    
    # Optimizer
    optimizer = optim.Adam(arcface_model.parameters(), lr=learning_rate)
    
    # Training loop
    logger.info(f"Training for {epochs} epochs...")
    arcface_model.train()
    
    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0
        
        for embeddings, labels in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
            embeddings = embeddings.to(device)
            labels = labels.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            
            # ArcFace forward with angular margin loss
            logits = criterion(embeddings, labels)
            loss = nn.CrossEntropyLoss()(logits, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0
        logger.info(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")
    
    # Save the trained model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/arcface_model.pth'
    
    torch.save({
        'model_state_dict': arcface_model.state_dict(),
        'criterion_state_dict': criterion.state_dict(),
        'num_classes': dataset.num_classes,
        'label_encoder': dataset.label_encoder,
        'embedding_dim': embedding_dim
    }, model_path)
    
    logger.info(f"✅ ArcFace model saved to {model_path}")
    logger.info("🎯 TRUE Angular Margin Loss (cos(θ + m)) is NOW ACTIVATED!")
    
    return True

if __name__ == "__main__":
    print("🔥 ArcFace Training with TRUE Angular Margin Loss")
    print("=" * 50)
    
    # Train the model
    success = train_arcface_model(epochs=50)
    
    if success:
        print("\n✅ Training completed successfully!")
        print("🎯 Angular margin loss is now ACTIVE")
        print("🔄 Restart your dashboard to use ArcFace")
    else:
        print("\n❌ Training failed. Please check the logs.")
