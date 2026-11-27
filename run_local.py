import ipaddress
import os
import secrets
import socket
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_APP_INDEX = PROJECT_ROOT / "desktop_app" / "build" / "web" / "index.html"


def _lan_address() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
            connection.connect(("8.8.8.8", 80))
            address = connection.getsockname()[0]
        if ipaddress.ip_address(address).is_private:
            return address
    except OSError:
        pass
    try:
        for result in socket.getaddrinfo(
            socket.gethostname(),
            None,
            socket.AF_INET,
            socket.SOCK_DGRAM,
        ):
            address = result[4][0]
            parsed_address = ipaddress.ip_address(address)
            if parsed_address.is_private and not parsed_address.is_loopback:
                return address
    except OSError:
        pass
    raise SystemExit(
        "No se pudo detectar la dirección de red del PC. Conéctalo a la misma "
        "red Wi-Fi que el iPhone y vuelve a intentarlo."
    )


def main() -> None:
    if not WEB_APP_INDEX.is_file():
        raise SystemExit(
            "No encuentro la app web. Ejecuta run_local.ps1 desde la carpeta "
            "principal del proyecto para compilarla."
        )

    access_code = secrets.token_urlsafe(18)
    os.environ["ELIANDANCE_LOCAL_ACCESS_CODE"] = access_code
    lan_address = _lan_address()

    print()
    print("ElianDance AI está listo para la red local.")
    print(f"En el iPhone abre: http://{lan_address}:8000")
    print(f"Código de acceso local: {access_code}")
    print("No compartas este código ni abras el puerto 8000 a Internet.")
    print("Mantén esta ventana abierta mientras uses la app.", flush=True)
    print(flush=True)

    import uvicorn

    uvicorn.run("app.main:app", host=lan_address, port=8000)


if __name__ == "__main__":
    main()
