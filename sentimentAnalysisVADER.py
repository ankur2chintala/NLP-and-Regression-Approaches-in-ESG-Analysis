from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def sentiment_scores(sentence):
    sid_obj = SentimentIntensityAnalyzer()
    sentiment_dict = sid_obj.polarity_scores(sentence)

    print(f"Sentiment Scores: {sentiment_dict}")
    print(f"Negative Sentiment: {sentiment_dict['neg']*100}%")
    print(f"Neutral Sentiment: {sentiment_dict['neu']*100}%")
    print(f"Positive Sentiment: {sentiment_dict['pos']*100}%")
    
    if sentiment_dict['compound'] >= 0.25:
        print("Overall Sentiment: Positive")
    elif sentiment_dict['compound'] <= -0.25:
        print("Overall Sentiment: Negative")
    else:
        print("Overall Sentiment: Neutral")


env_sentences = {
    "The company achieved carbon neutrality across all operations this fiscal year.",
    "The firm was fined $5 million for repeated violations of environmental safety regulations.",
    "The annual sustainability report was released outlining carbon emissions and energy use.",
    "A 30% reduction in water consumption was recorded due to efficient resource management practices.",
    "Toxic waste was found improperly disposed near one of the company's manufacturing facilities.",
    "The organization continues to monitor air and water quality at its production sites.",
    "Renewable energy accounted for 80% of the company’s total energy consumption in 2024.",
    "Government authorities flagged the company’s operations for exceeding air pollution limits.",
    "The firm disclosed Scope 1 and Scope 2 emissions in its latest sustainability filing.",
    "A new initiative was launched to plant 10,000 trees in deforested areas near supply chain hubs."
}

soc_sentences = {
    "The company introduced a comprehensive parental leave policy covering all employees worldwide.",
    "Multiple reports emerged of forced labor practices in the company’s overseas supply chain.",
    "Employee turnover remained stable compared to last year.",
    "The organization hosted mental health awareness programs for employees and their families.",
    "The company faced criticism for gender pay disparities among senior leadership.",
    "A new diversity and inclusion council was established to improve representation at all levels.",
    "Workers staged protests over unsafe factory conditions in the southern manufacturing unit.",
    "The company's average employee training hours increased by 15% this year.",
    "The firm supported disaster relief efforts by donating essential supplies and logistics assistance.",
    "Allegations of workplace harassment prompted an internal investigation."
}

gov_sentences = {
    "The company adopted a new anti-corruption framework aligned with OECD standards.",
    "Regulatory authorities charged the firm’s CEO with insider trading.",
    "The board composition remained unchanged from the previous fiscal year.",
    "A whistleblower hotline was launched to report unethical behavior anonymously.",
    "The firm failed to disclose conflicts of interest in several high-profile board decisions.",
    "Shareholders approved a new policy linking executive bonuses to sustainability goals.",
    "Several top executives resigned following allegations of financial misreporting.",
    "The company published its governance charter outlining risk management responsibilities.",
    "Independent directors now make up 75% of the board, improving over last year’s 60%.",
    "The firm received a warning from the exchange for delays in filing annual reports."
}
print("Environment:")
for sentence in env_sentences:
    print(f"\nSentence: {sentence}")
    sentiment_scores(sentence)

print("\n\nSocial:")
for sentence in soc_sentences:
    print(f"\nSentence: {sentence}")
    sentiment_scores(sentence)

print("\n\nGovernance:")
for sentence in gov_sentences:
    print(f"\nSentence: {sentence}")
    sentiment_scores(sentence)