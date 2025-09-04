from flask import Flask, render_template, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from celery import Celery
import requests
from bs4 import BeautifulSoup
from transformers import pipeline, zero_shot_classification
import os
import random
from datetime import datetime

# Initialize Flask App
app = Flask(__name__)

# Configure SQLAlchemy with environment variable for database URL
app.config['SQLALCHEMY_DATABASE_URI'] = os.environ.get('DATABASE_URL')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# Celery configuration with environment variables
app.config['CELERY_BROKER_URL'] = os.environ.get('REDIS_URL')
app.config['CELERY_RESULT_BACKEND'] = os.environ.get('REDIS_URL')
celery = Celery(app.name, broker=app.config['CELERY_BROKER_URL'])
celery.conf.update(app.config)

# Celery Beat Schedule
celery.conf.update(
    CELERYBEAT_SCHEDULE = {
        'refresh_gossip_every_hour': {
            'task': 'app.refresh_gossip',
            'schedule': 3600.0,  # Run every hour (3600 seconds)
        },
    }
)

# Database Models
class NewsItem(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    headline = db.Column(db.String(200), nullable=False)
    snippet = db.Column(db.Text, nullable=False)
    image_url = db.Column(db.String(500))
    category = db.Column(db.String(50))
    full_content = db.Column(db.Text)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f'<NewsItem {self.headline}>'

# AI Models for NLP
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
CATEGORIES = ['Scandals', 'Relationships', 'Hollywood-Bollywood', 'Global-Stars']

# Helper Functions
def fetch_news(query):
    # This is a mock; you'd use a real API like Google News or a scraping tool
    print(f"Fetching news for {query}...")
    response = requests.get(f'https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en')
    soup = BeautifulSoup(response.content, 'xml')
    items = []
    for entry in soup.find_all('item'):
        title = entry.title.text if entry.title else "No Title"
        # We'll use the description or snippet as the summary for now
        snippet = entry.description.text if entry.description else "No Snippet"
        link = entry.link.text if entry.link else "#"
        items.append({'title': title, 'snippet': snippet, 'link': link})
    
    return items

@celery.task
def refresh_gossip():
    with app.app_context():
        # Scrape and process news
        all_news = []
        for cat in CATEGORIES:
            all_news.extend(fetch_news(f'celebrity gossip {cat}'))
        
        # Classify and save
        for item in all_news:
            if not NewsItem.query.filter_by(headline=item['title']).first():
                classification = classifier(item['title'], candidate_labels=CATEGORIES)
                category = classification['labels'][0]
                
                # We'll mock the full content for now, as summarization is resource-heavy
                full_content = item['snippet'] + " (This is a simplified version of the full article content.)"
                
                new_item = NewsItem(
                    headline=item['title'],
                    snippet=item['snippet'],
                    image_url=None, # Image fetching logic would be here
                    category=category,
                    full_content=full_content
                )
                db.session.add(new_item)
                
        db.session.commit()
        print("Gossip refreshed and database updated.")


# Create database tables if they don't exist
with app.app_context():
    db.create_all()
    # Initial run to populate the database on first start
    if not NewsItem.query.first():
        refresh_gossip.delay()

# Routes
@app.route('/')
def home():
    news = NewsItem.query.order_by(NewsItem.id.desc()).limit(15).all()
    return render_template('index.html', news=news)

@app.route('/category/<cat>')
def category(cat):
    if cat not in CATEGORIES: cat = 'Scandals'
    news = NewsItem.query.filter_by(category=cat).order_by(NewsItem.id.desc()).all()
    return render_template('category.html', news=news, category=cat)

@app.route('/article/<int:id>')
def article(id):
    item = NewsItem.query.get_or_404(id)
    return render_template('article.html', item=item)

@app.route('/search')
def search():
    query = request.args.get('q', '')
    results = NewsItem.query.filter(NewsItem.headline.ilike(f'%{query}%') | NewsItem.snippet.ilike(f'%{query}%')).order_by(NewsItem.id.desc()).all()
    return render_template('index.html', news=results)

@app.route('/api/news')
def api_news():
    news = NewsItem.query.order_by(NewsItem.id.desc()).limit(15).all()
    return jsonify([
        {'id': item.id, 'headline': item.headline, 'snippet': item.snippet, 'image_url': item.image_url}
        for item in news
    ])

if __name__ == '__main__':
    app.run(debug=True)