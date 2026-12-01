# ariel-bci-proxy-server
Proxy Server for the Ariel framework

## Paper

Sorino, P., Biancofiore, G. M., Lofù, D., Colafiglio, T., Lombardi, A., Narducci, F., Di Noia, T. **ARIEL: Brain-Computer Interfaces Meet Large Language Models for Emotional Support Conversation**. In: Adjunct Proceedings of the 32nd ACM Conference on User Modeling, Adaptation and Personalization (UMAP 2024), pp. 601-609.

https://dl.acm.org/doi/10.1145/3631700.3665193

## Usage

Pipeline to star the user-study
1. BCI device connection (connect_muse_2.py)
2. Run main
3. Open LabRecorder and prepare the environment for recording the EEG (all the user info and the available streams)
4. Run a keyboard listener with timestamp (to see in python as a parallel and silent service)
5. Start the front-end
6. Start the user study