class Diapause(_LifeStage):
    def __init__(self, 
                 config, 
                 n_bins_I=100,
                 min_I=0,
                 max_I=1.1880,
                 n_bins_D=100,
                 min_D=0,
                 max_D=1,
                 save=False,
                 file_path='',
                 save_rate=5,
                 write_rate=10,
                 precision=4,
                 alpha_I=2.0,
                 beta_I=5.0,
                 alpha_D=2.0,
                 beta_D=5.0,
                 mortality=0.1):
        super().__init__(config, save, file_path, save_rate, write_rate, precision)

        self.init_kernel_helpers(n_bins_I, min_I, max_I, n_bins_D, min_D, max_D)

        ## Assumed Parameters
        self.c = torch.tensor(-5.627108200)
        self.pdr_t = torch.tensor(0.059969414)
        self.pdr_t_2 = torch.tensor(0.010390411)
        self.pdr_t_4 = torch.tensor(-0.000007987)
        self.rp_c = torch.tensor(0.00042178)
        self.rs_c = torch.tensor(0.7633152)
        self.rs_rp = torch.tensor(-0.6404470)
        self.I_0 = torch.tensor(1.1880)
        self.A_1 = torch.tensor(1.56441438)
        self.A_2 = torch.tensor(0.46354992)
        self.A_min = torch.tensor(0.3)
        self.A_max = torch.tensor(1)
        self.t_min = torch.tensor(-5)
        self.t_max = torch.tensor(25)
        self.alpha = torch.tensor(2.00000)
        self.beta = torch.tensor(0.62062)
        self.gamma = torch.tensor(0.56000)

        ## Optimized Parameters
        self.alpha_I = torch.tensor(alpha_I,
                                    dtype=self.config.dtype,
                                    requires_grad=True)
        self.beta_I = torch.tensor(beta_I,
                                   dtype=self.config.dtype,
                                   requires_grad=True)
        self.alpha_D = torch.tensor(alpha_D,
                                    dtype=self.config.dtype,
                                    requires_grad=True)
        self.beta_D = torch.tensor(beta_D,
                                   dtype=self.config.dtype,
                                   requires_grad=True)
        self.mortality = torch.tensor(mortality,
                                      dtype=self.config.dtype, 
                                      requires_grad=True)
        
    def init_kernel_helpers(self, 
                            n_bins_I, 
                            min_I, 
                            max_I, 
                            n_bins_D, 
                            min_D, 
                            max_D):
        self.n_bins_I = n_bins_I
        self.min_I = min_I
        self.max_I = max_I
        self.n_bins_D = n_bins_D
        self.min_D = min_D
        self.max_D = max_D
        self.shape = (n_bins_I, n_bins_D)
        self.Is = torch.linspace(min_I, max_I, n_bins_I)
        self.Ds = torch.linspace(min_D, max_D, n_bins_D)
        self.from_I = torch.reshape(self.Is, (n_bins_I, 1, 1, 1))
        self.to_I = torch.reshape(self.Is, (1, 1, n_bins_I, 1))
        self.from_D = torch.reshape(self.Ds, (1, n_bins_D, 1, 1))
        self.to_D = torch.reshape(self.Ds, (1, 1, 1, n_bins_D))
        self.I_dif = torch.maximum(torch.tensor(0), self.to_I - self.from_I)
        self.D_dif = torch.maximum(torch.tensor(0), self.to_D - self.from_D)
        self.grid2d = torch.squeeze(torch.ones_like(self.from_I)*self.from_D)
        self.grid2d_for_transfer = self.grid2d >= 1
        self.input_grid2d = torch.zeros_like(self.grid2d)
        self.input_grid2d[0, 0] = 1

    def calc_mu_I(self, temp):
        Z = (self.t_max - temp) / (self.t_max - self.t_min)
        rp = 1 + self.rp_c*(torch.exp(Z)**6)
        rs = self.rs_c + self.rs_rp*rp
        # Here we calculate dI/dt from I* = I_0 - I
        mu_I = (
            self.config.delta_t
            * (torch.maximum(
                torch.tensor(0.0),
                -1 * (torch.maximum(
                    -self.I_0 + self.from_I,
                    (torch.log(rp)
                    * (-self.from_I
                       - rs)))))))
        # Change is expressed over entire input space, since
        # inhibitor depletion does not depend on development rate
        mu_I = torch.tile(mu_I, (1, self.n_bins_D, 1, 1)) 
        return mu_I
    
    def calc_mu_D(self, temp):
        Z = (self.t_max - temp) / (self.t_max - self.t_min)
        if temp <= self.t_min:
            A = self.A_min
        elif temp >= self.t_max:
            A = self.A_max
        else:
            A = 0.3 + 0.7*(1-Z)**(self.A_1 * (Z**self.A_2))
        pdr = torch.exp(self.c 
                        + self.pdr_t*temp 
                        + self.pdr_t_2*(temp**2) 
                        + self.pdr_t_4*(temp**4))
        mu_D = (
            self.config.delta_t
            * (torch.maximum(torch.tensor(0),
                            (pdr
                            * (1 - (self.I_0 - self.from_I)*A)))))
        return mu_D

    def build_kernel(self, temps, twoD=True):
        # Current strategy is to compute as a 4-D tensor to take advantage of broadcasting, then to 
        # reshape into a 2D matrix to take advantage of matrix multiplication.
        # To simplify calculations, we keep track of 1-I rather than I, so that
        # all traits are always increasing.
        mu_I = torch.tensor(0, dtype=self.config.dtype)
        mu_D = torch.tensor(0, dtype=self.config.dtype)
        for temp in temps:
            mu_I = mu_I + self.calc_mu_I(temp)
            mu_D = mu_D + self.calc_mu_D(temp)
        
        kernel_I_4D = util.BetaCDF(self.I_dif - 1/(2*(self.n_bins_I-1)),
                                    mu_I, self.alpha_I, self.beta_I)
        kernel_I_4D = torch.diff(kernel_I_4D,
                            dim=2, 
                            append=torch.ones((self.n_bins_I,
                                               self.n_bins_D,
                                               1,
                                               1)))

        kernel_D_4D = util.BetaCDF(self.D_dif - 1/(2*(self.n_bins_D-1)),
                                    mu_D, self.alpha_D, self.beta_D)
        kernel_D_4D = torch.diff(kernel_D_4D,
                            dim=3, 
                            append=torch.ones((self.n_bins_I,
                                               self.n_bins_D,
                                               1,
                                               1)))

        kernel_4D = kernel_I_4D * kernel_D_4D
        
        # Nans can be generated as some of the "state space" currently
        # contains unreachable states.
        #kernel_4D = torch.nan_to_num(kernel_4D)
        if twoD:
            # Need to reshape kernel so that it can be 
            # used in matrix-vector multiplication.
            kernel_2D = torch.reshape(kernel_4D, 
                                      (self.n_bins_I, 
                                       self.n_bins_D, 
                                       self.n_bins_I*self.n_bins_D))
            kernel_2D = torch.permute(kernel_2D, (2, 0, 1))
            kernel_2D = torch.reshape(kernel_2D, 
                                      (self.n_bins_I*self.n_bins_D, 
                                       self.n_bins_I*self.n_bins_D))
            
            # Also reshape to create means
            mu = torch.reshape(mu_I+mu_D, (1, self.n_bins_I*self.n_bins_D))
            kernel_2D = util.validate(kernel_2D, mu)
            return kernel_2D
        else:
            return kernel_4D
    
    def init_pop(self, total, position_I, scale_I, position_D=None, scale_D=None):
        if (position_D == None) and (scale_D == None):
            position_D = position_I
            scale_D = scale_I
        pop_I = util.LnormPDF(self.from_I, 
                              torch.tensor(position_I), 
                              torch.tensor(scale_I))
        pop_D = util.LnormPDF(self.from_D, 
                              torch.tensor(position_D), 
                              torch.tensor(scale_D))
        self.pop = torch.flatten(pop_I * pop_D)
        self.pop = self.pop*total/self.pop.sum()

    def get_transfers(self):
        pop_2D = torch.reshape(self.pop, self.shape)
        transfers = torch.sum(pop_2D*self.grid2d_for_transfer)
        pop_2D = pop_2D*~self.grid2d_for_transfer
        self.pop = torch.flatten(pop_2D)
        return transfers

    def add_transfers(self, transfers=0):
        pop_2D = torch.reshape(self.pop, self.shape)
        pop_2D = pop_2D + transfers*self.input_grid2d
        self.pop = torch.flatten(pop_2D)

    def write(self):
        # Aggregate outputs into single array and turn convert into
        # Pandas DataFrame which has nicer writing utilities.
        hist_pops = [pop.numpy().reshape(1, -1) 
                         for pop in self.hist_pops]
        arr = np.concatenate(hist_pops, axis=0)
        labels = [f'{x:.{self.precision}e}_{y:.{self.precision}e}' 
                  for x in self.Is for y in self.Ds]
        index = pd.MultiIndex.from_arrays([self.years, self.ydays],
                                          names=['year', 'yday'])
        df = pd.DataFrame(data=arr, 
                          index=index,
                          columns=labels)
        df.to_csv(self.file_path, 
                  mode='a', # Append to the write file if is exists
                  header = not os.path.exists(self.file_path), # Add Header once.
                  float_format=f'{{:.{self.precision}e}}'.format)