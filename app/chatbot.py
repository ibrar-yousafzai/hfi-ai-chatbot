from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd
import requests as req
import time

app = Flask(__name__)
CORS(app)

MISTRAL_API_KEY = "aznnD6xFHqjXpwKpMg5lJlOFe05J9kck"

pages = [
    {"page": "About Us", "url": "https://hfi.mfsys.ca/AboutUs", "content": """
HOT stands for Hands-On Transportation. Founded in 1999 by Steve Casey.
180 million pounds transported across North America per year.
Locations: Mississauga Ontario and Abbotsford British Columbia.
Three warehouses over 100000 sq ft. Serves Metro Costco and Loblaws.
Food Grade Certified warehouses. Smart Freight Dashboard for real-time visibility.
Modes: trucking air freight rail ocean logistics.
"""},
    {"page": "Transportation Services", "url": "https://hfi.mfsys.ca/AllTransportationServices", "content": """
TRUCKING: Full Truckload FTL and Less-Than-Truckload LTL across North America.
Equipment: dry vans reefers flatbeds straight trucks sprinter vans.
RAIL: Cost-effective long-haul. 53ft containers across Canada and USA.
OCEAN: FCL and LCL options for international freight.
AIR: Time-sensitive high-value shipments. Door-to-door worldwide.
"""},
    {"page": "Warehouse and Distribution", "url": "https://hfi.mfsys.ca/WarehouseDistributionServices", "content": """
Short and long-term storage in heated warehouse near Toronto.
Truck-level dock doors. Drive-in doors. Full inventory tracking.
20 minutes from Toronto Pearson International Airport.
Cross-docking and transloading for Canada and USA cross-border shipments.
"""},
    {"page": "Tradeshow Services", "url": "https://hfi.mfsys.ca/TradeshowServices", "content": """
End-to-end trade show logistics across North America.
Advance warehouse services pre-show shipping and receiving.
LTL FTL and expedited shipping. Move-in move-out coordination.
Flat-Rate pricing per skid or crate not per-hundredweight.
Cross-border Canada and USA.
"""},
    {"page": "Transit Times", "url": "https://hfi.mfsys.ca/TransitTimes", "content": """
LTL Transit Times from Mississauga Ontario in business days:
Alabama:4 Alaska:Call Arizona:3 Arkansas:5 California:4 Colorado:2
Connecticut:2 Delaware:4 Florida:3 Georgia:Call Hawaii:5 Idaho:2
Illinois:2 Indiana:3 Iowa:3 Kansas:3 Kentucky:4 Louisiana:2
Maine:2 Maryland:2 Massachusetts:1 Michigan:3 Minnesota:3 Mississippi:3
Missouri:4 Montana:3 Nebraska:5 Nevada:2 New Hampshire:2 New Jersey:5
New Mexico:2 New York:3 North Carolina:4 North Dakota:1 Ohio:3 Oklahoma:5
Oregon:1 Pennsylvania:2 Rhode Island:3 South Carolina:4 South Dakota:3
Tennessee:4 Texas:4 Utah:2 Vermont:2 Virginia:5 Washington:2
West Virginia:2 Wisconsin:4
"""},
    {"page": "Equipment", "url": "https://hfi.mfsys.ca/Equipment", "content": """
53 FOOT DRY VAN: Length 52ft6in Height 110in Width 99in. Air-ride wooden floors.
FLATBED: Oversized loads construction materials machinery.
DROP DECK: Taller loads exceeding height limits.
STRAIGHT TRUCK: Local regional deliveries.
REEFER: Perishable goods pharmaceuticals temperature-sensitive freight.
SPRINTER VAN: Expedited last-minute small deliveries.
"""},
    {"page": "Get A Quote", "url": "https://hfi.mfsys.ca/GetAQuote", "content": """
Quote types: Freight Quote Trade Show Quote Warehousing Quote.
Visit https://hfi.mfsys.ca/GetAQuote to fill the form.
Required: Pickup Location Delivery Location Freight Type Weight Shipping Date Dimensions.
Quick quote: Call 905-363-1865 or email info@shiphotfreight.com
"""},
    {"page": "Shipping Forms", "url": "https://hfi.mfsys.ca/ShippingForms", "content": """
Available: Bill of Lading Credit Application Shipping Application.
Address: 3580 Odyssey Drive Mississauga ON L5M 0Z9
Phone: 905-363-1865 | Email: info@shiphotfreight.com
HFI is a freight broker not a carrier.
"""},
    {"page": "Careers", "url": "https://hfi.mfsys.ca/Careers", "content": """
Current Openings:
1. Accounts Receivable Clerk Full-time Mississauga
2. Warehouse Associate Part-time Mississauga
Apply at https://hfi.mfsys.ca/Careers
Email resume to info@shiphotfreight.com with role in subject line.
"""},
    {"page": "Contact Us", "url": "https://hfi.mfsys.ca/ContactUs", "content": """
TORONTO: 3580 Odyssey Drive Mississauga ON L5M 0Z9
Phone: 905-363-1865 | Email: info@shiphotfreight.com
VANCOUVER: 2188 Mason St 160 Abbotsford BC V2T 0J8
Phone: 877-468-0101 | Email: info@shiphotfreight.com
"""},
]

df = pd.DataFrame(pages)
print(f"Knowledge Base: {df.shape[0]} pages loaded")

print("Loading model...")
embedder = SentenceTransformer("paraphrase-MiniLM-L3-v2")
embeddings = embedder.encode(df["content"].tolist(), show_progress_bar=True)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings).astype("float32"))
print(f"FAISS ready — {index.ntotal} vectors")


def search_knowledge_base(query, top_k=3):
    query_embedding = embedder.encode([query])
    distances, indices = index.search(np.array(query_embedding).astype("float32"), top_k)
    return [{"page": df.iloc[idx]["page"], "content": df.iloc[idx]["content"]} for idx in indices[0]]


def ask_hfi(query):
    time.sleep(0.5)
    results = search_knowledge_base(query)
    context = "\n\n---\n\n".join([f"[{r['page']}]\n{r['content'].strip()}" for r in results])

    prompt = f"""You are the AI assistant for Hot Freight International (HFI), a leading Canadian freight and logistics company.
Answer using ONLY the context below. If not in context say: "Please contact us at info@shiphotfreight.com or call 905-363-1865."
Be friendly, professional, and concise.

--- CONTEXT ---
{context}
--- END ---

Question: {query}
Answer:"""

    response = req.post(
        "https://api.mistral.ai/v1/chat/completions",
        headers={"Authorization": f"Bearer {MISTRAL_API_KEY}", "Content-Type": "application/json"},
        json={"model": "mistral-large-latest", "messages": [{"role": "user", "content": prompt}]}
    )

    result = response.json()
    if "choices" in result:
        return result["choices"][0]["message"]["content"]
    else:
        print("Mistral Error:", result)
        return "Sorry, please contact info@shiphotfreight.com or call 905-363-1865."


@app.route("/")
def home():
    return send_from_directory("templates", "indux.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    user_message = data.get("message", "")
    if not user_message:
        return jsonify({"error": "No message"}), 400
    return jsonify({"reply": ask_hfi(user_message)})


if __name__ == "__main__":
    app.run(debug=False, port=5000)