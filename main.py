#!/usr/bin/env python
from crew import EquipeDeAnaliseFinanceiraIaCrew

def run():
    inputs = {
        'empresa': 'Apple'  # Mude para qualquer empresa
    }
    EquipeDeAnaliseFinanceiraIaCrew().crew().kickoff(inputs=inputs)

if __name__ == "__main__":
    run()
