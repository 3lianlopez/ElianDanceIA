# ElianDanceIA
# ElianDanceIA

## Audio de salida y publicaciones manuales

En ambos flujos se puede conservar el audio original, añadir una pista de
música local con licencia, o probar la separación experimental de AudioSep.
La separación corre localmente en un entorno Python aislado; los vídeos no se
envían a servicios externos. La música extraída puede conservar sonidos del
juego o tener artefactos, así que hay que escucharla antes de usarla.
Con una pista local, la app puede analizar el audio original del vídeo completo
y proponer hasta 15 fragmentos coincidentes. La detección examina picos más
cercanos entre sí y compara una huella espectral para diferenciar secciones;
no transcribe ni reconoce la letra. La app permite escuchar 12 segundos de
cada candidato y elegirlo antes de renderizar. Si las coincidencias son
prácticamente iguales, se prioriza la primera. La elección se conserva en el
render y se ajusta al inicio del primer segmento del montaje. Si no se elige
manualmente, se usa la mejor coincidencia automática; si no hay una coincidencia
fiable, la pista empieza desde el principio y la app informa el resultado.
Los porcentajes mostrados son índices comparativos del análisis, no una
probabilidad calibrada de acierto.

## Categorías de efectos de baile

- **Inicio y gancho:** flash de apertura y entrada desde negro.
- **Transiciones:** flash en cada corte y glitch sincronizado.
- **Cámara y movimiento:** seguimiento del bailarín.
- **Música y ritmo:** zoom con bajos y flash en cada cuarto beat.
- **Color y textura:** color cinematográfico moderado y grano de película.

Los efectos se procesan localmente y pueden combinarse desde el editor. Son
herramientas creativas; no garantizan que un video se vuelva viral.

Para instalar AudioSep en Windows con una GPU NVIDIA compatible, desde
`ai_engine` ejecuta:

```powershell
.\scripts\setup_audiosep.ps1
```

La instalación utiliza Python 3.11, PyTorch 2.7.1 con CUDA 12.8 y la revisión
MIT `944583f18b84589dc965de3ad77525c945334252` de
[AudioSep](https://github.com/Audio-AGI/AudioSep). Descarga aproximadamente
3.6 GB de pesos, además del entorno CUDA/PyTorch. El primer uso también puede
descargar los archivos públicos de `roberta-base` a la caché local.

Después de instalar, reinicia el backend. Si no se encuentra el entorno o los
pesos, el endpoint de separación devolverá un error explícito; no se sustituirá
silenciosamente por el audio original.

Al renderizar, la app genera localmente una descripción y hashtags basados en
plantillas, sin consumir créditos de IA. El usuario debe copiarlos y subir el
vídeo manualmente en TikTok; la app no publica ni crea borradores mediante la
API de TikTok. Utiliza únicamente canciones propias o con licencia.
