The birdAppDemo project is meant to be a collection of examples that are refrenced in the JG AI Practioner study guide.

Element	Concept	What to Build
Fc	Function Calling	Implement tool use and API integration with LLMs. Design function schemas, handle responses, manage errors.
Vx	Vector Databases	Set up and query vector databases. Understand indexing, similarity metrics, and performance tradeoffs.
Rg	RAG (Advanced)	Build complete RAG pipelines. Implement chunking strategies, retrieval optimization, and context management.
Mm	Multi-modal	Work with vision and audio models. Understand input processing, use cases, and limitations.
Ag	Agents	Implement basic agentic loops. Understand planning, tool selection, observation, and termination conditions.
Fw	Frameworks	Gain proficiency in at least one major AI framework. Understand abstractions, patterns, and when to use them.
Sm	Small Models	Know when and how to use smaller models. Understand cost/latency/quality tradeoffs.
Cw	Context Windows	Implement context management strategies. Handle sliding windows, compression, and chunking. Optimize context for cost/quality tradeoffs.


bird-backend
This folder contains examples of each of these topics
1 RAG (also contains multi-modal and vector databases)
2 Function Call
3 Agent
4 Framework (LangChain)
5 Small Models
6 Context Window


Each of the examples will make use of one of these topics, explain how it works and why you might want to use that technology.

To run the application 

install python / dependencies

set up Qdrant

cd bird-backend/setup
python loadQdrantWithBirdData.py

Run any of the examples it will start a flask server on port 5000 that the ui of bird-frontend will connect to

bird-database 

The bird-database project is optional to run. You can just run loadQdrantWithBirdData.py in the setup folder of the bird-backend project to achive the same thing.

The python scripts will get data from ebirds and wikipedia, convert it to cip embeddings and store it in a Qdrant database that the backend can run against.

This is meant to be an example of vectorizing data so that it can be used in a RAG pipeline.


bird-frontend

This is a reactJS application that runs the frontend of the application

cd bird-frontend
npm run dev
