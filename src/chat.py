from search import search_prompt

def main():
    chain = search_prompt()

    if not chain:
        print("Não foi possível iniciar o chat. Verifique os erros de inicialização.")
        return

    print("Faça sua pergunta:")
    try:
        while True:
            pergunta = input("PERGUNTA: ")

            pergunta = pergunta.strip()

            if not pergunta:
                print("Por favor, digite uma pergunta válida.")
                continue

            if pergunta.lower() == "sair":
                break

            try:
                resposta = chain.invoke(pergunta)
                print(f"RESPOSTA: {resposta}\n")
            except Exception as e:
                print(f"Erro ao processar a pergunta: {e}")
                continue
    except (KeyboardInterrupt, EOFError):
        print()

    print("Chat encerrado.")

if __name__ == "__main__":
    main()