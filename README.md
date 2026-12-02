# GMM-model---trabalho-

## Simulador GMM

### Como usar

No terminal, na pasta do projeto, rode:

```bash
cd gmm-interactive-lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Abra o endereço mostrado no terminal (geralmente `http://localhost:8501`).

### O que ele faz

O simulador cria pontos em grupos e usa o GMM para tentar encontrá-los. Escolha a quantidade de pontos, grupos e componentes. Use **Próxima iteração** para avançar uma etapa ou **Executar até convergir** para rodar até o modelo estabilizar. O gráfico mostra os pontos e os grupos estimados.
