document.addEventListener('DOMContentLoaded', () => {
    const reviewInput = document.getElementById('review-input');
    const analyzeBtn = document.getElementById('analyze-btn');
    const resultSection = document.getElementById('result-section');
    const loader = document.getElementById('loader');
    
    // UI Elements
    const sentimentBadge = document.getElementById('sentiment-badge');
    const sentimentText = document.getElementById('sentiment-text');
    const confidenceBar = document.getElementById('confidence-bar');
    const confidenceText = document.getElementById('confidence-text');
    const descSentiment = document.getElementById('desc-sentiment');

    analyzeBtn.addEventListener('click', async () => {
        const review = reviewInput.value.trim();
        
        if (!review) {
            alert('Please enter a review to analyze.');
            return;
        }

        // Show Loader
        loader.classList.remove('hidden');
        resultSection.classList.add('hidden');
        analyzeBtn.disabled = true;

        try {
            const response = await fetch('http://localhost:8000/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ review })
            });

            if (!response.ok) throw new Error('API Error');

            const data = await response.json();
            displayResult(data);
        } catch (error) {
            console.error('Error:', error);
            alert('Could not connect to the backend. Is it running?');
        } finally {
            loader.classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    });

    function displayResult(data) {
        // Reset and show results
        resultSection.classList.remove('hidden');
        
        // Update Text
        sentimentText.textContent = data.sentiment;
        descSentiment.textContent = data.sentiment;
        confidenceText.textContent = `Confidence Score: ${(data.confidence * 100).toFixed(1)}%`;
        
        // Update Badge Color
        sentimentBadge.className = 'sentiment-badge'; // Reset
        let accentColor = '#94a3b8';

        if (data.label === 'POSITIVE') {
            sentimentBadge.classList.add('badge-positive');
            accentColor = '#4ade80';
        } else if (data.label === 'NEGATIVE') {
            sentimentBadge.classList.add('badge-negative');
            accentColor = '#f87171';
        } else {
            sentimentBadge.classList.add('badge-neutral');
            accentColor = '#94a3b8';
        }

        // Update Progress Bar
        confidenceBar.style.width = `${data.confidence * 100}%`;
        confidenceBar.style.backgroundColor = accentColor;
    }
});
