"""
Trust Score Module for Fake News Detection
Converts model probabilities to interpretable 0-100 trust scores
"""

import numpy as np


class TrustScoreCalculator:
    """
    Calculates trust scores from model predictions
    
    Trust Score Interpretation:
    - 0-20: Very Low Trust (Highly likely fake)
    - 21-40: Low Trust (Likely fake)
    - 41-60: Moderate Trust (Uncertain)
    - 61-80: High Trust (Likely real)
    - 81-100: Very High Trust (Highly likely real)
    """
    
    @staticmethod
    def calculate_trust_score(probability_real, probability_fake=None):
        """
        Calculate trust score from model probabilities
        
        The trust score represents confidence that the news is REAL.
        Higher scores = more trustworthy/real
        Lower scores = less trustworthy/fake
        
        Args:
            probability_real (float): Probability that news is real (0-1)
            probability_fake (float): Probability that news is fake (0-1), optional
            
        Returns:
            float: Trust score (0-100)
        """
        # Validate input
        if probability_real < 0 or probability_real > 1:
            raise ValueError("Probability must be between 0 and 1")
        
        # Calculate trust score (0-100 scale)
        trust_score = probability_real * 100
        
        return trust_score
    
    @staticmethod
    def get_trust_level(trust_score):
        """
        Convert numerical trust score to categorical level
        
        Args:
            trust_score (float): Trust score (0-100)
            
        Returns:
            str: Trust level category
        """
        if trust_score >= 81:
            return "Very High Trust"
        elif trust_score >= 61:
            return "High Trust"
        elif trust_score >= 41:
            return "Moderate Trust"
        elif trust_score >= 21:
            return "Low Trust"
        else:
            return "Very Low Trust"
    
    @staticmethod
    def get_trust_color(trust_score):
        """
        Get color code for trust score visualization
        
        Args:
            trust_score (float): Trust score (0-100)
            
        Returns:
            str: Color name or hex code
        """
        if trust_score >= 81:
            return "darkgreen"  # Very High Trust
        elif trust_score >= 61:
            return "green"       # High Trust
        elif trust_score >= 41:
            return "orange"      # Moderate Trust
        elif trust_score >= 21:
            return "orangered"   # Low Trust
        else:
            return "red"         # Very Low Trust
    
    @staticmethod
    def get_recommendation(trust_score):
        """
        Get recommendation based on trust score
        
        Args:
            trust_score (float): Trust score (0-100)
            
        Returns:
            str: Recommendation text
        """
        if trust_score >= 81:
            return "This content appears highly trustworthy. However, always verify from multiple reliable sources."
        elif trust_score >= 61:
            return "This content appears trustworthy. Consider verifying key claims from authoritative sources."
        elif trust_score >= 41:
            return "Uncertain classification. Exercise caution and verify information from multiple credible sources."
        elif trust_score >= 21:
            return "This content shows signs of potential misinformation. Verify all claims carefully."
        else:
            return "Strong indicators of misinformation detected. Cross-check all facts with reliable sources."
    
    @staticmethod
    def get_detailed_analysis(probability_real, probability_fake):
        """
        Get comprehensive trust analysis
        
        Args:
            probability_real (float): Probability that news is real (0-1)
            probability_fake (float): Probability that news is fake (0-1)
            
        Returns:
            dict: Detailed trust analysis
        """
        trust_score = TrustScoreCalculator.calculate_trust_score(probability_real)
        
        analysis = {
            'trust_score': float(trust_score),
            'trust_level': TrustScoreCalculator.get_trust_level(trust_score),
            'trust_color': TrustScoreCalculator.get_trust_color(trust_score),
            'recommendation': TrustScoreCalculator.get_recommendation(trust_score),
            'probability_real': float(probability_real),
            'probability_fake': float(probability_fake),
            'confidence': float(max(probability_real, probability_fake)),
            'uncertainty': float(abs(probability_real - probability_fake))
        }
        
        return analysis


def calculate_trust_score(probability_real, probability_fake=None):
    """
    Simple function to calculate trust score
    
    Args:
        probability_real (float): Probability that news is real (0-1)
        probability_fake (float): Probability that news is fake (0-1), optional
        
    Returns:
        float: Trust score (0-100)
    """
    calculator = TrustScoreCalculator()
    return calculator.calculate_trust_score(probability_real, probability_fake)


def get_trust_analysis(probability_real, probability_fake):
    """
    Get comprehensive trust analysis
    
    Args:
        probability_real (float): Probability that news is real (0-1)
        probability_fake (float): Probability that news is fake (0-1)
        
    Returns:
        dict: Detailed trust analysis
    """
    calculator = TrustScoreCalculator()
    return calculator.get_detailed_analysis(probability_real, probability_fake)


def format_trust_score_display(trust_score, probability_real, probability_fake):
    """
    Format trust score for display
    
    Args:
        trust_score (float): Trust score (0-100)
        probability_real (float): Probability that news is real (0-1)
        probability_fake (float): Probability that news is fake (0-1)
        
    Returns:
        str: Formatted display string
    """
    calculator = TrustScoreCalculator()
    
    level = calculator.get_trust_level(trust_score)
    recommendation = calculator.get_recommendation(trust_score)
    
    display = f"""
╔══════════════════════════════════════════════════════════╗
║                    TRUST SCORE ANALYSIS                  ║
╚══════════════════════════════════════════════════════════╝

Trust Score: {trust_score:.1f}/100
Trust Level: {level}

Probabilities:
  • Real News: {probability_real*100:.2f}%
  • Fake News: {probability_fake*100:.2f}%

Recommendation:
{recommendation}

═══════════════════════════════════════════════════════════
"""
    
    return display


if __name__ == "__main__":
    """
    Example usage and demonstrations
    """
    
    print("Trust Score Calculator - Examples")
    print("="*60)
    
    # Example scenarios
    scenarios = [
        ("Highly Trustworthy", 0.95, 0.05),
        ("Trustworthy", 0.75, 0.25),
        ("Uncertain", 0.55, 0.45),
        ("Suspicious", 0.30, 0.70),
        ("Highly Suspicious", 0.10, 0.90)
    ]
    
    calculator = TrustScoreCalculator()
    
    for scenario_name, prob_real, prob_fake in scenarios:
        print(f"\n{scenario_name} Scenario:")
        print("-"*60)
        
        trust_score = calculator.calculate_trust_score(prob_real)
        analysis = calculator.get_detailed_analysis(prob_real, prob_fake)
        
        print(f"Probability Real: {prob_real*100:.1f}%")
        print(f"Probability Fake: {prob_fake*100:.1f}%")
        print(f"Trust Score: {trust_score:.1f}/100")
        print(f"Trust Level: {analysis['trust_level']}")
        print(f"Recommendation: {analysis['recommendation'][:80]}...")
    
    print("\n" + "="*60)
    
    # Example of formatted display
    print("\nExample Formatted Display:")
    print(format_trust_score_display(75.0, 0.75, 0.25))
    
    print("\nTrust Score Interpretation Guide:")
    print("-"*60)
    print("81-100: Very High Trust - Content appears highly reliable")
    print("61-80:  High Trust - Content appears trustworthy")
    print("41-60:  Moderate Trust - Uncertain, verify carefully")
    print("21-40:  Low Trust - Likely misinformation")
    print("0-20:   Very Low Trust - Strong indicators of fake news")
    print("="*60)