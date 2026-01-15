# Create file: create_sample_pdfs.py
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os

def create_sample_pdf(filename):
    """Create a sample tractor loan quotation PDF"""
    
    c = canvas.Canvas(filename, pagesize=letter)
    width, height = letter
    
    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "TRACTOR LOAN QUOTATION")
    
    # Details
    c.setFont("Helvetica", 12)
    y = height - 100
    
    details = [
        "Dealer Name: ABC Motors Private Limited",
        "Contact: 9876543210",
        "Address: Delhi, India",
        "",
        "Tractor Details:",
        "Model: Mahindra 575 DI",
        "Horse Power: 47 HP",
        "Engine Type: Diesel",
        "",
        "Asset Details:",
        "Asset Cost: ₹850,000",
        "Down Payment: ₹170,000",
        "Loan Amount: ₹680,000",
        "Interest Rate: 8.5% p.a.",
        "Tenure: 60 months",
        "",
        "Terms & Conditions:",
        "1. Document verification required",
        "2. Insurance mandatory",
        "3. Valid for 30 days",
        "",
        "Authorized Signature: _________________",
        "Date: 14/01/2026"
    ]
    
    for detail in details:
        c.drawString(50, y, detail)
        y -= 20
    
    c.save()
    print(f"✓ Created: {filename}")

# Create multiple sample PDFs
os.makedirs('data', exist_ok=True)

for i in range(1, 4):
    filename = f'data/quotation_{i:03d}.pdf'
    create_sample_pdf(filename)

print("✓ 3 sample PDFs created in data/ folder")
