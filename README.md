# intelligent_customersupport_chatbot
# Intelligent Customer Support Chatbot Using NLP and Generative AI
https://intelligentcustomersupportchatbot-lb7lzgh9rwuen8djqcwk4w.streamlit.app/ this is the link of the chatbot created in streamlit

## 1. Project Overview

The Intelligent Customer Support Chatbot is an NLP and Generative AI-based application developed to assist customers with common banking-related queries. The chatbot uses Natural Language Processing techniques, semantic search and Generative AI to understand customer questions, retrieve relevant information and generate appropriate responses. The main aim of this project is to develop an interactive customer support system that can provide general guidance for frequently encountered banking issues.

## 2. Project Objectives

The primary objective of this project is to develop an intelligent chatbot that can understand and respond to common banking queries. The project focuses on applying Natural Language Processing techniques for text processing and intent classification, using Sentence Transformers to generate semantic embeddings, and implementing FAISS for efficient similarity-based information retrieval. It also aims to integrate a transformer-based language model for response generation and deploy the developed chatbot as an interactive web application using Streamlit.

## 3. Technologies Used

Python was used as the primary programming language for developing the project. Pandas and NumPy were used for data manipulation and numerical operations, while Scikit-learn was used for machine learning and intent classification. Sentence Transformers was used to generate semantic embeddings, and FAISS was implemented for similarity-based FAQ retrieval. The FLAN-T5 model from Hugging Face Transformers was integrated for natural language response generation, with PyTorch serving as the deep learning framework. Google Colab was used as the development environment, GitHub was used for version control and project storage, and Streamlit Community Cloud was used for deploying the chatbot.

## 4. Dataset Description

The project uses the Banking77 dataset obtained from Hugging Face. This dataset contains banking-related customer queries categorized into 77 different intent classes. For the FAQ retrieval component, a dataset containing 385 records was prepared with customer questions, generic banking support answers and their corresponding intent categories. This dataset was used to generate sentence embeddings and construct the FAISS similarity-search index. The answers are generic guidance templates and do not represent verified policies of any particular bank.

## 5. Implementation Process

The project began with loading and exploring the Banking77 dataset to understand its structure, customer queries and intent categories. Exploratory Data Analysis was performed to examine the distribution of different banking intents and understand the characteristics of the dataset.

The next stage involved text preprocessing, where the customer queries were converted into lowercase and unnecessary punctuation and characters were removed. Tokenization was performed to divide sentences into individual words, stopwords were removed to eliminate commonly occurring words, and lemmatization was applied to convert words into their base forms.

After preprocessing, a machine learning model was developed for intent classification. TF-IDF vectorization was used to convert text data into numerical features, and Logistic Regression was trained to classify customer queries into their respective intent categories. The model was evaluated using accuracy, a classification report and a confusion matrix, achieving approximately 87% classification accuracy.

For semantic search, the Sentence Transformer model named all-MiniLM-L6-v2 was used to generate numerical embeddings from the FAQ questions. These embeddings were stored in a FAISS index, which enables similarity-based retrieval of relevant FAQ records when a customer submits a query.

Generative AI was then integrated into the chatbot using the FLAN-T5 model. The retrieved FAQ information was provided as context to the language model, allowing it to generate natural language responses based on the available information. Instructions were included to prevent the chatbot from inventing banking policies, fees or timelines and to direct customers to official bank support when additional assistance is required.

Finally, an interactive application was developed using Streamlit. The application allows customers to enter banking-related questions and receive chatbot responses through a conversational interface. Chat history was maintained using Streamlit session state, and basic detection mechanisms were introduced to warn users against sharing sensitive information such as passwords, PINs and OTPs.

## 6. Challenges Faced and Solutions

During the development of this project, several technical challenges were encountered and resolved.

One of the initial challenges was related to dataset preparation. The FAQ dataset initially contained only a small number of records instead of the intended 385 records. This issue was resolved by reconstructing the FAQ dataset using the Banking77 dataset and ensuring that it contained 385 records across 77 intent categories. The FAISS index was subsequently regenerated using the corrected dataset.

Another challenge was improving the accuracy of semantic search. During testing, the chatbot sometimes retrieved unrelated FAQs for customer queries. For example, a question about blocking a lost debit card was initially matched with an FAQ about a reversed card payment. To improve the retrieval process, dedicated keyword-based responses were introduced for selected common banking questions alongside the semantic search mechanism.

Dependency and library installation issues were also encountered during Streamlit deployment. The application initially displayed a ModuleNotFoundError related to the joblib library. The requirements file and deployment configuration were checked, the Python version was adjusted, and the deployment process was troubleshot to resolve the issue.

Another deployment challenge involved selecting the correct main application file. The initial configuration referred to streamlit_app.py, whereas the actual application file was named app.py. This issue was resolved by correcting the main file path and deploying the application using the appropriate GitHub repository and branch.

The initial chatbot also produced generic responses and sometimes provided irrelevant information. To improve response quality, dedicated responses were introduced for selected banking queries, keyword matching was improved, and a relevance threshold was incorporated into the semantic retrieval workflow.

## 7. Results and Outcomes

The project successfully produced an FAQ dataset containing 385 records across 77 banking intent categories. Sentence Transformer embeddings were generated and stored using FAISS for similarity-based FAQ retrieval. The separate Logistic Regression intent classification experiment achieved approximately 87% accuracy. FLAN-T5 was integrated for natural language response generation, and an interactive chatbot application was developed and successfully deployed using Streamlit Community Cloud.

The deployed chatbot was tested using different banking-related queries, including lost debit cards, duplicate transactions, account balance enquiries, ATM cash withdrawal problems and delayed bank transfers. Dedicated responses were introduced for selected common queries to improve the relevance of chatbot answers.

## 8. Future Enhancements

In the future, the chatbot can be improved by expanding the FAQ dataset with more comprehensive and verified banking information and enhancing semantic retrieval accuracy. The response generation system can be further developed to improve contextual understanding and provide more consistent answers. A more comprehensive intent classification mechanism can also be integrated into the deployed application. Additional improvements may include multilingual support, stronger sensitive-information detection and integration with verified banking support resources.

## 9. Conclusion

The Intelligent Customer Support Chatbot demonstrates the practical application of Natural Language Processing, Machine Learning, semantic search and Generative AI in developing an interactive customer support system. Through this project, practical experience was gained in dataset preparation, exploratory data analysis, text preprocessing, machine learning model development, model evaluation, sentence embeddings, vector similarity search and transformer-based text generation.

The project also provided valuable hands-on experience in integrating different machine learning and deep learning technologies, developing a web application using Streamlit, managing project files through GitHub and deploying an AI-based application on a cloud platform. It also provided practical experience in identifying technical issues, debugging dependencies and improving chatbot response quality.

**Project Disclaimer:** This chatbot is an educational prototype designed to provide general banking guidance. It does not connect to actual banking systems, access customer accounts or perform financial transactions. Customers should contact their respective banks through official support channels for account-specific assistance.
