import os
import yaml
from crewai import LLM, Agent, Crew, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai_tools import SerperScrapeWebsiteTool, SerperDevTool

@CrewBase
class EquipeDeAnaliseFinanceiraIaCrew:
    """Equipe de Análise Financeira com IA"""

    def __init__(self):
        self.base_directory = os.path.dirname(__file__)
        self.agents_config = self._load_config("agents")
        self.tasks_config = self._load_config("tasks")

    def _load_config(self, name):
        path = os.path.join(self.base_directory, "config", f"{name}.yaml")
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)

    @agent
    def julia___analista_de_dados_financeiros(self) -> Agent:
        return Agent(
            config=self.agents_config["julia___analista_de_dados_financeiros"],
            tools=[SerperScrapeWebsiteTool()],
            llm=LLM(
                model=os.getenv("MODEL_NAME", "llama3-8b-8192"),
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
                temperature=0.7,
            ),
            allow_delegation=False,
            verbose=True,
        )

    @agent
    def pedro___analista_de_sentimento_de_mercado(self) -> Agent:
        return Agent(
            config=self.agents_config["pedro___analista_de_sentimento_de_mercado"],
            tools=[SerperDevTool()],
            llm=LLM(
                model=os.getenv("MODEL_NAME", "llama3-8b-8192"),
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
                temperature=0.7,
            ),
            allow_delegation=False,
            verbose=True,
        )

    @agent
    def key___jornalista_financeiro_senior(self) -> Agent:
        return Agent(
            config=self.agents_config["key___jornalista_financeiro_senior"],
            tools=[],
            llm=LLM(
                model=os.getenv("MODEL_NAME", "llama3-8b-8192"),
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1",
                temperature=0.7,
            ),
            allow_delegation=False,
            verbose=True,
        )

    @task
    def coleta_de_dados_financeiros(self) -> Task:
        return Task(
            config=self.tasks_config["coleta_de_dados_financeiros"],
            agent=self.julia___analista_de_dados_financeiros,
        )

    @task
    def analise_de_sentimento_de_mercado(self) -> Task:
        return Task(
            config=self.tasks_config["analise_de_sentimento_de_mercado"],
            agent=self.pedro___analista_de_sentimento_de_mercado,
        )

    @task
    def redacao_do_artigo_final(self) -> Task:
        return Task(
            config=self.tasks_config["redacao_do_artigo_final"],
            agent=self.key___jornalista_financeiro_senior,
            context=[
                self.coleta_de_dados_financeiros,
                self.analise_de_sentimento_de_mercado,
            ],
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.sequential,
            verbose=True,
        )
