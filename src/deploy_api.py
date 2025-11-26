"""
API Deployment Script
Run: python scripts/deploy_api.py
"""

import uvicorn
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from production_api import app

def main():
    """Deploy the API"""
    print("="*80)
    print("🚀 DEPLOYING FRAUD DETECTION API")
    print("="*80)
    
    print("\n📍 API will be available at:")
    print("   - Local: http://localhost:8000")
    print("   - Docs: http://localhost:8000/docs")
    print("   - Health: http://localhost:8000/health")
    
    print("\n⚡ Starting server...")
    print("   Press CTRL+C to stop")
    print("="*80 + "\n")
    
    uvicorn.run(
        "production_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

if __name__ == "__main__":
    main()